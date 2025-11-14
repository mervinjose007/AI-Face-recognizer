import cv2 as cv
import numpy as np
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk

threshold = 79
haar = cv.CascadeClassifier(cv.data.haarcascades + "haarcascade_frontalface_default.xml")
haar_profile = cv.CascadeClassifier(cv.data.haarcascades + "haarcascade_profileface.xml")

players = ["ronaldo", "messi", "neymar"]

features = np.load("features.npy", allow_pickle=True)
labels = np.load("labels.npy", allow_pickle=True)

face_reco = cv.face.LBPHFaceRecognizer_create()
face_reco.read("face_trained.yml")

root = tk.Tk()
root.title("Face Recognition")
root.geometry("900x700")
root.configure(bg="#2c3e50")

def on_enter(e): e.widget.config(bg="#00a8ff")
def on_leave(e): e.widget.config(bg="#0984e3")
def on_enter_cam(e): e.widget.config(bg="#4cd137")
def on_leave_cam(e): e.widget.config(bg="#44bd32")

def display_image(img):
    img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    height, width = img.shape[:2]
    max_height = 500
    max_width = 850
    if height > max_height or width > max_width:
        scale = min(max_width/width, max_height/height)
        new_width = int(width * scale)
        new_height = int(height * scale)
        img_rgb = cv.resize(img_rgb, (new_width, new_height))
    img_pil = Image.fromarray(img_rgb)
    img_tk = ImageTk.PhotoImage(img_pil)
    image_label.config(image=img_tk)
    image_label.image = img_tk

def select_and_process():
    path = filedialog.askopenfilename(title="Select Image",
                                      filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")])
    if not path:
        return
    img = cv.imread(path)
    if img is None:
        status_label.config(text="Error: Image not found!", fg="red")
        return
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    faces_rect = haar.detectMultiScale(gray, 1.1, 4)
    if len(faces_rect) == 0:
        faces_rect = haar_profile.detectMultiScale(gray, 1.1, 4)
    if len(faces_rect) == 0:
        cv.putText(img, "IT IS NOT HUMAN", (30, 50), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        status_label.config(text="REJECTED - No Face Detected", fg="red")
        display_image(img)
        return
    recognized = False
    recognized_name = ""
    for (x, y, w, h) in faces_rect:
        faces_roi = gray[y:y+h, x:x+w]
        label, confidence = face_reco.predict(faces_roi)
        if confidence < threshold:
            color = (0, 255, 0)
            name = "Accepted"
            recognized = True
            recognized_name = name
        else:
            color = (0, 0, 255)
            name = "Unknown"
        cv.putText(img, name, (x, y-10), cv.FONT_HERSHEY_COMPLEX, 1.0, color, 2)  
        cv.rectangle(img, (x, y), (x+w, y+h), color, 2)
    if recognized:
        status_label.config(text=f"ACCEPTED - {recognized_name.upper()}", fg="green")
    else:
        status_label.config(text="REJECTED - Unknown Person", fg="red")
    display_image(img)
def start_webcam():
    threshold1=40
    capture = cv.VideoCapture(0)
    
    if not capture.isOpened():
        status_label.config(text="Cannot connect to webcam")
        return
    
    status_label.config(text="Webcam Started - Press 'x' to stop")
    
    while True:
        ret, frame = capture.read()                    
  
        if not ret:
            break
        
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        faces_rect = haar.detectMultiScale(gray, 1.1, 4)
        
        if len(faces_rect) == 0:
            faces_rect = haar_profile.detectMultiScale(gray, 1.1, 4)
        
        for (x, y, w, h) in faces_rect:
            faces_roi = gray[y:y+h, x:x+w]
            label, confidence = face_reco.predict(faces_roi)
            
            if confidence < threshold1:
                color = (0, 255, 0)
                name = "Accepted"
            else:
                color = (0, 0, 255)
                name = "Rejected"
            
            cv.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv.putText(frame, name, (x, y-10), cv.FONT_HERSHEY_COMPLEX, 1.0, color, 2)
        
        cv.imshow("Webcam Recognition", frame)
        
        if cv.waitKey(1) & 0xFF == ord('x'):
            break
    
    capture.release()
    cv.destroyAllWindows()
    status_label.config(text="Webcam Stopped")    

main_frame = tk.Frame(root, bg="#1e293b", bd=4, relief="ridge")
main_frame.pack(pady=25, padx=25, fill="both", expand=True)
upload_label = tk.Label(main_frame, text="Choose an Option", font=("Helvetica", 20, "bold"),bg="#1e293b", fg="white")
upload_label.pack(pady=20)
btn_frame = tk.Frame(main_frame, bg="#1e293b")
btn_frame.pack(pady=10)
select_btn = tk.Button(btn_frame, text="📁 Upload Image", command=select_and_process,font=("Helvetica", 14, "bold"), bg="#0984e3", fg="white", relief="flat", padx=25, pady=12, width=15)
select_btn.grid(row=0, column=0, padx=15)
select_btn.bind("<Enter>", on_enter)
select_btn.bind("<Leave>", on_leave)
webcam_btn = tk.Button(btn_frame, text="📷 Start Webcam", command=start_webcam,font=("Helvetica", 14, "bold"), bg="#44bd32", fg="white",relief="flat", padx=25, pady=12, width=15)
webcam_btn.grid(row=0, column=1, padx=15)
webcam_btn.bind("<Enter>", on_enter_cam)
webcam_btn.bind("<Leave>", on_leave_cam)
image_frame = tk.Frame(main_frame, bg="#0c0f1a", bd=4, relief="sunken")
image_frame.pack(pady=20, padx=30, fill="both", expand=True)
image_label = tk.Label(image_frame, text="🖼️ Image will appear here",font=("Helvetica", 16, "italic"), fg="#a0aec0", bg="#0c0f1a")
image_label.pack(expand=True)
status_label = tk.Label(root, text="Ready", font=("Helvetica", 14, "bold"),bg="#0c0f1a", fg="white", pady=10)
status_label.pack(fill="x", side="bottom")

root.mainloop()

    



    

