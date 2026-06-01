import cv2
import gradio as gr

from detect import detect_image, load_model


MODEL = load_model()


def run_ui_detection(image):
    if image is None:
        return None, "Upload or capture an image to start detection."

    annotated_frame, result = detect_image(MODEL, image, output_path="results.jpg")
    preview = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

    detection_count = 0 if result.boxes is None else len(result.boxes)
    summary = f"Saved to results.jpg | {detection_count} detections"
    return preview, summary


with gr.Blocks(title="YOLOv8 Quickstart") as demo:
    gr.Markdown(
        """
        # YOLOv8 Object Detection UI
        Upload an image or use your webcam, then run detection to save the annotated result.
        """
    )

    with gr.Row():
        input_image = gr.Image(
            label="Input Image",
            sources=["upload", "webcam"],
            type="numpy",
        )
        output_image = gr.Image(label="Annotated Output")

    detect_button = gr.Button("Run Detection", variant="primary")
    status_text = gr.Textbox(label="Status", interactive=False)

    detect_button.click(
        fn=run_ui_detection,
        inputs=input_image,
        outputs=[output_image, status_text],
    )

if __name__ == "__main__":
    demo.launch()