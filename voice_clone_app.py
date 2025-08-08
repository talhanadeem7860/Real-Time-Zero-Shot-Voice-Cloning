import gradio as gr
from TTS.api import TTS
import torch
import os

# --- Configuration & Model Loading ---

# Check if a GPU is available and set the device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Using device: {device}")

# Define the model path
model_name = "tts_models/multilingual/multi-dataset/xtts_v2"

print(f"[INFO] Loading Coqui TTS model: {model_name}...")
# Instantiate the TTS model

try:
    tts = TTS(model_name).to(device)
    print("[INFO] Model loaded successfully.")
except Exception as e:
    print(f"[ERROR] Could not load the TTS model. Please check your installation and internet connection.")
    print(e)
    # Create a dummy tts object if loading fails, so the app can still launch and show an error.
    tts = None

# --- Core Synthesis Function ---

def clone_voice(text, reference_audio, language):
    """
    Clones a voice from a reference audio clip and synthesizes the given text.
    """
    if tts is None:
        return None, "Error: TTS model is not available."

    if not text or not reference_audio:
        return None, "Please provide both text and a reference audio clip."

    # Define the output path for the generated speech
    output_path = "output.wav"
    
    print("[INFO] Starting voice synthesis...")
    try:
        # Perform the text-to-speech synthesis
        tts.tts_to_file(
            text=text,
            speaker_wav=reference_audio, # Path to the reference audio
            language=language,
            file_path=output_path
        )
        print(f"[INFO] Synthesis complete. Audio saved to {output_path}")
        return output_path, "Synthesis successful!"
    except Exception as e:
        print(f"[ERROR] An error occurred during synthesis: {e}")
        return None, f"An error occurred: {e}"

# --- Gradio Web Interface ---

def create_interface():
    """
    Creates and launches the Gradio web interface for the voice cloner.
    """
    with gr.Blocks(theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # Real-Time Zero-Shot Voice Cloning
            Provide a 5-15 second audio clip of a voice you want to clone. Then, type the text you want the cloned voice to speak.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                # Input for the reference voice
                audio_input = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    label="Your Voice Sample (5-15 seconds of clean audio)"
                )
            
            with gr.Column(scale=2):
                # Input for the text to be synthesized
                text_input = gr.Textbox(
                    label="Text to Synthesize",
                    placeholder="Enter your text here...",
                    lines=3
                )
                
                # Dropdown for language selection
                lang_input = gr.Dropdown(
                    label="Language",
                    choices=["en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko"],
                    value="en"
                )
                
                # Button to trigger the synthesis
                generate_button = gr.Button("Clone and Generate Speech", variant="primary")
        
        with gr.Row():
            # Output for the status and the generated audio
            status_output = gr.Textbox(label="Status", interactive=False)
            audio_output = gr.Audio(label="Cloned Voice Output")

        # Connect the button to the core function
        generate_button.click(
            fn=clone_voice,
            inputs=[text_input, audio_input, lang_input],
            outputs=[audio_output, status_output]
        )

    # Launch the Gradio app
    print("[INFO] Launching Gradio interface...")
  
    demo.launch(share=True)

if __name__ == "__main__":
    if tts:
        create_interface()
    else:
        print("[FATAL] Cannot launch the application because the TTS model failed to load.")