import cv2
import numpy as np
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
import os

# Function to send an email alert with the anomaly image attached
def send_email_alert(image_path):
    try:
        print("Sending email alert...")
        msg = MIMEMultipart()
        msg["Subject"] = "Test CCTV Alert with Anomaly Image"
        msg["From"] = "laddusharma123321@gmail.com"
        msg["To"] = "karanguptaagra60@gmail.com"

        # Add email body text
        body = "Anomaly detected in the test video feed. Please find the attached image."
        msg.attach(MIMEText(body, "plain"))

        # Attach the image file
        with open(image_path, "rb") as attachment:
            part = MIMEBase("application", "octet-stream")
            part.set_payload(attachment.read())
            encoders.encode_base64(part)
            part.add_header("Content-Disposition", f"attachment; filename={os.path.basename(image_path)}")
            msg.attach(part)

        # Send the email
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login("laddusharma123321@gmail.com", "movolzxnljsxmchk")
            server.sendmail(msg["From"], [msg["To"]], msg.as_string())
        print("Email sent successfully.")
    except Exception as e:
        print(f"Failed to send email: {e}")

# Load YOLO
print("Loading YOLO model...")
net = cv2.dnn.readNet("yolov3.weights", "yolov3.cfg")
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
print("YOLO model loaded.")

# Load class labels
with open("coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]
print("Classes loaded:", classes)

# Video path
# video_path = "sample_video2.mp4"
cap = cv2.VideoCapture("https://192.168.1.3:8080/video")#"http://192.168.1.5:8080/video"
if not cap.isOpened():
    print("Error: Video file could not be opened.")
    exit()

frame_count = 0
print("Starting video processing...")
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("End of video or read error.")
        break

    # Process every 3rd frame
    if frame_count % 3 == 0:
        frame = cv2.resize(frame, (640, 480))  # Downscale for lower memory use
        height, width = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (320, 320), (0, 0, 0), True, crop=False)
        net.setInput(blob)
        outs = net.forward(output_layers)

        class_ids, confidences, boxes = [], [], []
        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                if confidence > 0.5:
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)

                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)

                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
        for i in range(len(boxes)):
            if i in indexes:
                x, y, w, h = boxes[i]
                label = str(classes[class_ids[i]])
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # Trigger email notification with image attachment
                if label in ["person", "car"]:
                    print("Anomaly detected:", label)
                    # Save the current frame as an image
                    image_path = "anomaly_frame.jpg"
                    cv2.imwrite(image_path, frame)
                    # Send email with the saved image
                    send_email_alert(image_path)
                    # Optionally, delete the image file after sending
                    os.remove(image_path)

        cv2.imshow("Video Feed with Anomaly Detection", frame)

    frame_count += 1
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Video processing complete.")
