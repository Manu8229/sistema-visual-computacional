"""
POC: Migration of a small part of PyQt UI to customtkinter.
This file implements a small CTk GUI that hooks the sensitivity slider to the existing
OptimizedImageProcessor.sensitivity property and runs a single detection for testing.

It is intentionally small and non-invasive — does not change existing files.
"""

import customtkinter as ctk
import threading
import queue
import cv2
from pathlib import Path
from PIL import Image, ImageTk
import numpy as np

# Importing existing classes from the project (safe: the other file only runs main on __main__)
from config_manager import ConfigurationManager
from sistema_inspecao_otimizado import OptimizedImageProcessor

# CTk setup
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")

class CTkPOC(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("POC - CTk Sensibilidade")
        self.geometry("900x600")

        # Image processor and config
        self.config_manager = ConfigurationManager()
        self.image_processor = OptimizedImageProcessor(self.config_manager)

        # Threadsafe result queue
        self.result_queue = queue.Queue()

        # UI components
        self.setup_ui()
        self.poll_queue()

    def setup_ui(self):
        # Top frame: controls
        top_frame = ctk.CTkFrame(self)
        top_frame.pack(side="top", fill="x", padx=12, pady=12)

        # Sensitivity label
        self.lbl_sens = ctk.CTkLabel(top_frame, text=f"Sensibilidade: {self.image_processor.sensitivity:.2f}%")
        self.lbl_sens.pack(side="left", padx=10)

        # Slider maps 0.1%-5.0% with two decimals via steps
        self.sens_slider = ctk.CTkSlider(top_frame, from_=0.1, to=5.0, number_of_steps=49, command=self.on_slider_change)
        self.sens_slider.set(self.image_processor.sensitivity)
        self.sens_slider.pack(side="left", padx=20, expand=True, fill="x")

        # Test button
        self.btn_test = ctk.CTkButton(top_frame, text="Testar Limiar (POC)", command=self.run_detection)
        self.btn_test.pack(side="right", padx=10)

        # Result area (image + text)
        self.result_frame = ctk.CTkFrame(self)
        self.result_frame.pack(side="top", fill="both", expand=True, padx=12, pady=8)

        self.lbl_result_text = ctk.CTkLabel(self.result_frame, text="Resultado: -")
        self.lbl_result_text.pack(side="top", pady=8)

        # Image label to show mask/result
        self.canvas = ctk.CTkLabel(self.result_frame, text="(nenhuma imagem)")
        self.canvas.pack(side="top", pady=8, anchor="center")

    def on_slider_change(self, val):
        # customtkinter sends float; store directly on image_processor
        self.image_processor.sensitivity = float(val)
        self.lbl_sens.configure(text=f"Sensibilidade: {self.image_processor.sensitivity:.2f}%")

    def run_detection(self):
        # Run a sample detection in a background thread
        self.btn_test.configure(state="disabled")
        threading.Thread(target=self._detection_worker, daemon=True).start()

    def _detection_worker(self):
        try:
            # Use the first shape in 'Imagens Shape Aprovadas' and references (if available)
            shape_dir = Path("Imagens Shape Aprovadas")
            ref_dir = Path("imagens/reference") if Path("imagens/reference").exists() else Path("imagens/normal")

            # List images
            shapes = list(shape_dir.glob("**/*.[jp][pn]g")) if shape_dir.exists() else []
            refs = list(ref_dir.glob("**/*.[jp][pn]g")) if ref_dir.exists() else []

            if not shapes or not refs:
                self.result_queue.put((False, 0.0, None, "Nenhuma imagem de teste ou referencia encontrada"))
                return

            shape_img_path = shapes[0]
            shape_img = cv2.imread(str(shape_img_path))

            # Preprocess references using the same method as the original app
            referencias = self.image_processor.preprocess_reference_images(str(ref_dir))

            result = self.image_processor.detect_defects_optimized(shape_img, referencias)

            # Put result in queue (approved, percentage, mask)
            self.result_queue.put((True, result[1], result[2], f"Usando shape: {shape_img_path.name} - Sens: {self.image_processor.sensitivity:.2f}%"))

        except Exception as e:
            self.result_queue.put((False, 0.0, None, f"Erro: {e}"))
        finally:
            # Re-enable button
            self.result_queue.put(("_enable_button", None, None, None))

    def poll_queue(self):
        try:
            while not self.result_queue.empty():
                item = self.result_queue.get_nowait()
                if item[0] == "_enable_button":
                    self.btn_test.configure(state="normal")
                    continue
                ok, perc, mask, msg = item
                if not ok:
                    self.lbl_result_text.configure(text=f"Erro: {msg}")
                else:
                    self.lbl_result_text.configure(text=f"{msg} | Resultado: {perc:.2f}%")
                    if mask is not None:
                        # Convert mask for display
                        mask_cv = (mask if len(mask.shape) == 2 else cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY))
                        mask_rgb = cv2.cvtColor(mask_cv, cv2.COLOR_GRAY2RGB)
                        pil = Image.fromarray(mask_rgb)
                        pil = pil.resize((640, 480))
                        self.photo = ImageTk.PhotoImage(pil)
                        self.canvas.configure(image=self.photo, text="")
        except Exception as e:
            print(f"Erro no poll_queue: {e}")
        finally:
            self.after(100, self.poll_queue)


if __name__ == "__main__":
    app = CTkPOC()
    app.mainloop()
