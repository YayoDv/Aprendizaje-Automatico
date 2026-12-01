"""
Interfaz sencilla (Tkinter) para detectar si hay un gato en una imagen.
Ejecutar:  python app.py
"""
import base64
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2

from cat_detector import DetectorGatos, cargar_imagen

MAX_LADO = 400


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("¿Hay un gato?")
        self.root.geometry("520x620")
        self.root.resizable(False, False)

        self.detector = None
        self.foto = None  # referencia para que Tk no borre la imagen

        tk.Label(root, text="Detector de gatos", font=("Segoe UI", 18, "bold")).pack(pady=10)

        self.btn = tk.Button(
            root, text="Cargar imagen", font=("Segoe UI", 12),
            command=self.elegir_imagen, state="disabled", padx=12, pady=6,
        )
        self.btn.pack(pady=5)

        self.lbl_img = tk.Label(root, text="Aquí aparecerá tu imagen", width=50, height=18,
                                bg="#eeeeee", fg="#666666")
        self.lbl_img.pack(pady=10)

        self.lbl_res = tk.Label(root, text="Cargando modelo...", font=("Segoe UI", 16, "bold"))
        self.lbl_res.pack(pady=5)

        self.lbl_det = tk.Label(root, text="", font=("Segoe UI", 10), justify="left", fg="#444444")
        self.lbl_det.pack()

        threading.Thread(target=self.cargar_modelo, daemon=True).start()

    def cargar_modelo(self):
        try:
            self.detector = DetectorGatos()
            self.root.after(0, lambda: (
                self.btn.config(state="normal"),
                self.lbl_res.config(text="Listo, carga una imagen"),
            ))
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror(
                "Error", f"No se pudo cargar el modelo:\n{e}"))

    def elegir_imagen(self):
        ruta = filedialog.askopenfilename(
            title="Selecciona una imagen",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Todos", "*.*")],
        )
        if not ruta:
            return
        try:
            img = cargar_imagen(ruta)
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        self.mostrar_imagen(img)
        self.lbl_res.config(text="Analizando...", fg="black")
        self.lbl_det.config(text="")
        self.btn.config(state="disabled")
        threading.Thread(target=self.analizar, args=(img,), daemon=True).start()

    def mostrar_imagen(self, img):
        h, w = img.shape[:2]
        escala = min(MAX_LADO / w, MAX_LADO / h, 1.0)
        chica = cv2.resize(img, (int(w * escala), int(h * escala)))
        ok, png = cv2.imencode(".png", chica)
        datos = base64.b64encode(png.tobytes())
        self.foto = tk.PhotoImage(data=datos)
        self.lbl_img.config(image=self.foto, text="", width=chica.shape[1], height=chica.shape[0])

    def analizar(self, img):
        try:
            es_gato, prob, top3 = self.detector.predecir(img)
            self.root.after(0, lambda: self.mostrar_resultado(es_gato, prob, top3))
        except Exception as e:
            self.root.after(0, lambda: (
                messagebox.showerror("Error", str(e)),
                self.btn.config(state="normal"),
            ))

    def mostrar_resultado(self, es_gato, prob, top3):
        if es_gato:
            self.lbl_res.config(text=f"¡Sí hay un gato! ({prob*100:.1f}%)", fg="#1b8a3a")
        else:
            self.lbl_res.config(text=f"No hay un gato ({prob*100:.1f}% de gato)", fg="#c0392b")
        #detalle = "Lo que más vio el modelo:\n" + "\n".join(
        #   f"  • {nombre.replace('_', ' ')}: {p*100:.1f}%" for _, nombre, p in top3
        #)
        #self.lbl_det.config(text=detalle)
        self.btn.config(state="normal")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
