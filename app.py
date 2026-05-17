import gradio as gr
import cv2
import numpy as np
import imageio
from ultralytics import YOLO
import time
import requests

# ============================================================
# MODEL
# ============================================================
model = YOLO("yolov8n.pt")

# ============================================================
# TWILIO HELPER
# ============================================================
def send_whatsapp_alert(sid, token, from_num, to_num, message):
    if not sid or not token or not from_num or not to_num:
        return "⚠️ Twilio Credentials Incomplete. Alert not sent."
    
    try:
        # Twilio whatsapp numbers must be prefixed with 'whatsapp:'
        if not from_num.startswith("whatsapp:"):
            from_num = f"whatsapp:{from_num}"
        if not to_num.startswith("whatsapp:"):
            to_num = f"whatsapp:{to_num}"
            
        url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
        payload = {
            "From": from_num,
            "To": to_num,
            "Body": message
        }
        
        response = requests.post(url, data=payload, auth=(sid, token))
        
        if response.status_code in [200, 201]:
            data = response.json()
            return f"✅ Alert sent! Message SID: {data.get('sid', 'Unknown')}"
        else:
            return f"❌ Error sending alert: {response.status_code} - {response.text}"
            
    except Exception as e:
        return f"❌ Error sending alert: {str(e)}"

# ============================================================
# HEATMAP HELPER
# ============================================================
def create_heatmap(frame, boxes):
    # Blank canvas
    h, w = frame.shape[:2]
    heatmap = np.zeros((h, w), dtype=np.float32)
    
    for box in boxes:
        x1, y1, x2, y2 = box
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        # Add a burst of density at the center
        cv2.circle(heatmap, (cx, cy), 40, 1, -1)
        
    # Gaussian Blur for smooth density
    heatmap = cv2.GaussianBlur(heatmap, (99, 99), 0)
    
    # Normalize to 0-255
    if np.max(heatmap) > 0:
        heatmap = (heatmap / np.max(heatmap) * 255).astype(np.uint8)
    else:
        heatmap = heatmap.astype(np.uint8)
        
    # Apply Colormap (Red for high, Green for low) - COLORMAP_JET
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # Overlay on original frame cleanly
    overlay = cv2.addWeighted(frame, 0.6, heatmap_colored, 0.4, 0)
    return overlay

# ============================================================
# IMAGE DETECTION
# ============================================================
def detect_image(img, threshold, sid, token, from_num, to_num, logs):
    if img is None:
        return None, None, "0", "AWAITING INPUT...", logs

    frame = np.array(img)
    # Lowered confidence to 0.25 and added standard iou for better crowd detection
    results = model(frame, classes=0, imgsz=640, conf=0.25, iou=0.45, verbose=False)
    boxes = results[0].boxes.xyxy.cpu().numpy()

    # Removed the destructive custom distance filter! 
    # YOLO's built-in NMS (iou) handles overlapping boxes much better.
    count = len(boxes)
    
    # Draw standard boxes
    plotted = results[0].plot()
    plotted = cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)
    
    # Draw Density Heatmap
    heatmap_overlay = create_heatmap(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), boxes)

    log_msg = ""
    if count > threshold:
        status = "🚨 CROWD ALERT: THRESHOLD EXCEEDED"
        log_msg = send_whatsapp_alert(sid, token, from_num, to_num, f"🚨 ACTUAL ALERT! Crowd density of {count} detected, exceeding threshold of {threshold}. Please check cameras.")
    else:
        status = "✅ NORMAL"
        
    log_time = time.strftime("%Y-%m-%d %H:%M:%S")
    new_log = f"[{log_time}] Status: {status} | Count: {count}\n{log_msg}" if log_msg else f"[{log_time}] Status: {status} | Count: {count}"
    
    updated_logs = f"{new_log}\n{'-'*30}\n{logs}"

    return plotted, heatmap_overlay, str(count), status, updated_logs

# ============================================================
# VIDEO DETECTION (WITH PREDICTIVE TIME-SERIES)
# ============================================================
def detect_video(video, threshold, sid, token, from_num, to_num, logs):
    if video is None:
        return None, None, "0", "NO VIDEO", "N/A", logs

    reader = imageio.get_reader(video)
    
    # Two outputs: Standard & Heatmap
    output_std = "output_std.mp4"
    output_hm = "output_hm.mp4"
    
    writer_std = imageio.get_writer(output_std, fps=6, codec="libx264")
    writer_hm = imageio.get_writer(output_hm, fps=6, codec="libx264")

    peak = 0
    frame_id = 0
    
    # Time-series history for Prediction
    history = []
    predictive_alert_sent = False
    pred_status = "Not Enough Data"
    final_log_msg = ""

    for frame in reader:
        if frame_id % 10 == 0:
            small = cv2.resize(frame, (416, 234))
            results = model(small, classes=0, imgsz=416, conf=0.25, iou=0.45, verbose=False)
            boxes = results[0].boxes.xyxy.cpu().numpy()

            count = len(boxes)
            peak = max(peak, count)
            
            # Predictive Time-Series Analysis
            history.append(count)
            if len(history) > 10:
                history.pop(0)

            if len(history) == 10 and count < threshold and not predictive_alert_sent:
                # Calculate growth rate over the window
                growth_rate = (history[-1] - history[0]) / 10.0
                
                if growth_rate > 0:
                    # frames until threshold is breached
                    frames_to_hit = (threshold - count) / growth_rate
                    # Assuming 30fps original video, processed every 10th frame = 1/3 sec per processed frame
                    time_to_hit_secs = frames_to_hit * (10 / 30.0) 
                    
                    if 0 < time_to_hit_secs < 180: # If breach within 3 mins
                        prob = min(99, max(80, int(80 + (growth_rate * 10))))
                        pred_status = f"⚠️ {prob}% chance of breach in ~{int(time_to_hit_secs/60)}m {int(time_to_hit_secs%60)}s"
                        
                        # Anti-spam: Send only one predictive alert per video run if prob >= 80
                        if prob >= 80:
                            msg = f"⚠️ PREDICTIVE ALERT: High probability ({prob}%) of threshold breach in the next {int(time_to_hit_secs/60)} mins. Please monitor."
                            log_msg = send_whatsapp_alert(sid, token, from_num, to_num, msg)
                            final_log_msg += f"\n[PREDICTION TRIGGERED] {msg} -> {log_msg}"
                            predictive_alert_sent = True
                else:
                    pred_status = "Stable / Declining"

            # Render standard output
            plotted = results[0].plot()
            final_std = cv2.resize(plotted, (640, 360))
            writer_std.append_data(final_std)
            
            # Render Heatmap output
            plotted_hm = create_heatmap(small, boxes)
            final_hm = cv2.resize(plotted_hm, (640, 360))
            writer_hm.append_data(final_hm)

        frame_id += 1

    writer_std.close()
    writer_hm.close()

    # Actual Alert Check (at end of video or live)
    if peak > threshold:
        status = "🚨 CROWD ALERT: THRESHOLD EXCEEDED"
        msg = f"🚨 ACTUAL ALERT! Peak crowd density of {peak} detected in video, exceeding threshold of {threshold}."
        log_msg = send_whatsapp_alert(sid, token, from_num, to_num, msg)
        final_log_msg += f"\n[ACTUAL BREACH LOG] {msg} -> {log_msg}"
    else:
        status = "✅ NORMAL"

    log_time = time.strftime("%Y-%m-%d %H:%M:%S")
    new_log = f"[{log_time}] Status: {status} | Peak Count: {peak}{final_log_msg}"
    
    updated_logs = f"{new_log}\n{'-'*30}\n{logs}"

    return output_std, output_hm, str(peak), status, pred_status, updated_logs

# ============================================================
# UI (DASHBOARD STYLE)
# ============================================================
# Premium theme supporting light/dark toggle out of the box
theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont('Inter'), 'ui-sans-serif', 'system-ui', 'sans-serif']
)

custom_css = """
.main-row { margin-top: 20px; }
"""

with gr.Blocks(title="AI Campus Safety System") as demo:
    
    logs_state = gr.State("")

    gr.HTML("""
    <div style="text-align: center; padding: 20px; border-bottom: 2px solid var(--border-color-primary);">
        <h1 style="font-size: 3em; margin-bottom: 10px;">🛡️ AI-Powered Campus Safety & Crowd Management</h1>
        <p style="font-size: 1.2em; color: var(--body-text-color-subdued);">PS-01: Real-time Crowd Density Heatmaps & Predictive Alerts</p>
    </div>
    """)
    
    with gr.Row(elem_classes="main-row"):
        
        # LEFT COLUMN: Controls & Settings
        with gr.Column(scale=1, min_width=300):
            with gr.Accordion("⚙️ System Configuration", open=True):
                gr.Markdown("### Threshold Settings")
                global_threshold = gr.Slider(1, 50, value=10, step=1, label="Crowd Alert Threshold")
                
                gr.Markdown("### 📱 Twilio WhatsApp Integration")
                gr.Markdown("Enter Twilio Sandbox credentials below to enable live WhatsApp alerts. (Leave blank to bypass)")
                tw_sid = gr.Textbox(label="Account SID", placeholder="AC...", type="password")
                tw_token = gr.Textbox(label="Auth Token", placeholder="Your Auth Token", type="password")
                tw_from = gr.Textbox(label="Twilio Sandbox Number", placeholder="e.g. +14155238886", info="Usually starts with +1415...")
                tw_to = gr.Textbox(label="Admin Phone Number", placeholder="e.g. +919876543210", info="Include country code")

        # MIDDLE COLUMN: Feed & Detection
        with gr.Column(scale=3):
            with gr.Tabs():
                with gr.Tab("📷 Live Image Feed"):
                    img_input = gr.Image(type="pil", label="Upload Security Camera Frame")
                    btn_image = gr.Button("🔍 Analyze Frame & Generate Heatmap", variant="primary", size="lg")
                    
                    gr.Markdown("### Processing Results")
                    with gr.Row():
                        img_output = gr.Image(label="Detection Overlay")
                        img_hm_output = gr.Image(label="Live Density Heatmap")
                
                with gr.Tab("🎥 Video Feed Analysis"):
                    vid_input = gr.Video(label="Upload Security Camera Footage")
                    btn_video = gr.Button("🔍 Analyze Footage & Generate Heatmap", variant="primary", size="lg")
                    
                    gr.Markdown("### Processing Results")
                    with gr.Row():
                        vid_output = gr.Video(label="Detection Overlay")
                        vid_hm_output = gr.Video(label="Live Density Heatmap")

        # RIGHT COLUMN: Dashboard & Alerts
        with gr.Column(scale=1, min_width=300):
            gr.Markdown("### 📊 Live Statistics")
            status_box = gr.Textbox(label="Current Status", value="AWAITING INPUT...", lines=2)
            pred_box = gr.Textbox(label="🔮 Predictive Status (Video Only)", value="N/A", lines=2)
            count_box = gr.Textbox(label="Detected Crowd Size", value="0")
            
            gr.Markdown("### 📜 System Logs & Alerts")
            log_box = gr.Textbox(label="Activity Log", lines=10, interactive=False)

    btn_image.click(
        fn=detect_image,
        inputs=[img_input, global_threshold, tw_sid, tw_token, tw_from, tw_to, logs_state],
        outputs=[img_output, img_hm_output, count_box, status_box, logs_state]
    ).then(
        fn=lambda logs: logs,
        inputs=[logs_state],
        outputs=[log_box]
    )

    btn_video.click(
        fn=detect_video,
        inputs=[vid_input, global_threshold, tw_sid, tw_token, tw_from, tw_to, logs_state],
        outputs=[vid_output, vid_hm_output, count_box, status_box, pred_box, logs_state]
    ).then(
        fn=lambda logs: logs,
        inputs=[logs_state],
        outputs=[log_box]
    )

# ============================================================
# LAUNCH
# ============================================================
if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, theme=theme, css=custom_css) 