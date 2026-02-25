# -*- coding: utf-8 -*-
"""
Title: XAI-based Bond Strength Prediction Software
Description: PyQt6 based graphical user interface for real-time inference using the trained ML model.
"""

import sys
import os
import joblib
import pandas as pd
import sklearn
import sklearn.svm
import sklearn.preprocessing
import sklearn.neighbors
import sklearn.tree
import sklearn.ensemble
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QGridLayout,
                             QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
                             QPushButton, QGroupBox, QMessageBox, QSizePolicy)
from PyQt6.QtGui import QPixmap, QFont, QPainter, QIcon
from PyQt6.QtCore import Qt, QRect

# ================= Configuration =================
MODEL_PATH = 'best_model.pkl'
SCALER_PATH = 'scaler.pkl'
SHAP_IMAGE_PATH = 'shap_chart.tif'
ICON_FILENAME = 'app_icon.ico'

# Font settings
FONT_FAMILY = "Arial"
FONT_SIZE = 10.5

# Input features configuration (Name, Symbol parts, Unit, Min, Max, Default)
INPUT_FEATURES = [
    ("Concrete axial compressive strength", [("f", "i"), ("c", "sub")], "MPa", 17.60, 128.00, 29.33),
    ("SFCB diameter", [("d", "n")], "mm", 10.00, 22.00, 12),
    ("Ratio of bond length to diameter", [("l", "n"), ("/", "n"), ("d", "n")], "-", 2.08, 14.96, 5),
    ("Steel core diameter", [("d", "i"), ("s", "sub")], "mm", 1.99, 16.13, 6),
    ("FRP thickness", [("t", "i"), ("f", "sub")], "mm", 0.68, 6.36, 3),
    ("Sectional steel ratio", [("α", "n"), ("s", "sub")], "-", 0.11, 0.80, 0.23),
    ("Cover thickness ratio", [("c", "i"), ("/", "n"), ("d", "i")], "-", 2.00, 8.30, 5.75),
    ("SFCB elastic modulus", [("E", "i"), ("1", "sub")], "GPa", 61.60, 175.00, 72.3),
    ("SFCB yield strength", [("f", "i"), ("y", "sub")], "MPa", 117.19, 391.40, 150.2),
    ("Post-yield elastic modulus", [("E", "i"), ("2", "sub")], "GPa", 4.99, 89.80, 25.74),
    ("Secondary stiffness ratio", [("E", "i"), ("2", "sub"), ("/", "n"), ("E", "i"), ("1", "sub")], "-", 0.05, 0.72,
     0.356),
    ("SFCB ultimate strength", [("f", "i"), ("u", "sub")], "MPa", 248.29, 1482.08, 798.5),
]

# Authors Information (To modify authors, simply edit this list)
AUTHORS_INFO = [
    {"name": "Author 1", "img": "author_1.png", "url": "https://github.com/"},
    {"name": "Author 2", "img": "author_2.png", "url": "https://github.com/"},
    {"name": "Author 3", "img": "author_3.png", "url": "https://github.com/"},
    {"name": "Author 4", "img": "author_4.png", "url": "https://github.com/"},
    {"name": "Author 5", "img": "author_5.png", "url": "https://github.com/"}
]

def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_path, relative_path)


# ================= Custom Image Widget =================
class AspectLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScaledContents(False)  # Disable default scaling, use custom painting
        self.m_pixmap = None

    def setPixmap(self, p):
        self.m_pixmap = p
        self.update()  # Trigger repaint

    def paintEvent(self, event):
        if not self.m_pixmap or self.m_pixmap.isNull():
            super().paintEvent(event)
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        size = self.size()
        scaled_pix = self.m_pixmap.scaled(size, Qt.AspectRatioMode.KeepAspectRatio,
                                          Qt.TransformationMode.SmoothTransformation)
        x = (size.width() - scaled_pix.width()) // 2
        y = (size.height() - scaled_pix.height()) // 2
        painter.drawPixmap(x, y, scaled_pix)


# ================= Main GUI Window =================
class BondApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("XAI-based Bond Strength Predictor for SFCB and Concrete")
        self.setFixedSize(850, 600)

        # Set application icon
        icon_path = resource_path(ICON_FILENAME)
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        self.setStyleSheet(f"""
            QMainWindow {{ background-color: #F9F9F9; }}
            QGroupBox {{ 
                font-family: {FONT_FAMILY}; font-size: {FONT_SIZE}pt; font-weight: bold; 
                color: #003366; border: 1px solid #CCCCCC; margin-top: 10px; background-color: #F9F9F9;
            }}
            QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 3px; }}
            QLabel {{ font-family: {FONT_FAMILY}; font-size: {FONT_SIZE}pt; color: black; }}
            QLineEdit {{ 
                font-family: {FONT_FAMILY}; font-size: {FONT_SIZE}pt; padding: 3px; 
                border: 1px solid #999999; background-color: white; border-radius: 2px;
            }}
            QPushButton {{
                font-family: {FONT_FAMILY}; font-size: {FONT_SIZE}pt; font-weight: bold;
                background-color: #002060; color: white; border-radius: 4px; padding: 6px;
            }}
            QPushButton:hover {{ background-color: #004080; }}
            QPushButton:pressed {{ background-color: #001030; }}
        """)

        self.inputs = []
        self.model = None
        self.scaler = None

        self.init_ui()
        self.load_resources()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 10, 20, 20)
        main_layout.setSpacing(10)

        # === Top Section ===
        top_layout = QHBoxLayout()
        main_layout.addLayout(top_layout, stretch=1)

        group_input = QGroupBox("Input parameters")
        layout_input = QGridLayout()
        layout_input.setVerticalSpacing(5)

        group_range = QGroupBox("Range of applications of the model")
        layout_range = QGridLayout()
        layout_range.setVerticalSpacing(5)

        for i, (name, sym_parts, unit, min_v, max_v, def_v) in enumerate(INPUT_FEATURES):
            html_sym = self.parts_to_html(sym_parts)
            unit_str = f" ({unit})" if unit != "-" else ""
            layout_input.addWidget(QLabel(f"{name}, {html_sym}{unit_str}"), i, 0)
            le = QLineEdit(str(def_v))
            le.setFixedWidth(80)
            le.setAlignment(Qt.AlignmentFlag.AlignRight)
            layout_input.addWidget(le, i, 1)
            self.inputs.append(le)
            layout_range.addWidget(QLabel(f"{min_v} ≤ {html_sym}{unit_str} ≤ {max_v}"), i, 0)

        group_input.setLayout(layout_input)
        group_range.setLayout(layout_range)
        top_layout.addWidget(group_input, 1)
        top_layout.addWidget(group_range, 1)

        # === Bottom Section ===
        bottom_layout = QHBoxLayout()
        main_layout.addLayout(bottom_layout, stretch=1)

        # SHAP Group
        self.group_shap = QGroupBox("SHAP Interpretation")
        layout_shap = QVBoxLayout()
        self.lbl_shap_img = AspectLabel()
        self.lbl_shap_img.setStyleSheet("background-color: white; border: 1px solid #DDD;")
        self.lbl_shap_img.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout_shap.addWidget(self.lbl_shap_img)
        self.group_shap.setLayout(layout_shap)

        # Results Group
        frame_result = QWidget()
        layout_result = QVBoxLayout()
        layout_result.setContentsMargins(20, 20, 0, 0)

        hbox_btns = QHBoxLayout()
        btn_predict = QPushButton("Predict")
        btn_predict.setFixedWidth(100)
        btn_predict.clicked.connect(self.predict)
        btn_cancel = QPushButton("Cancel")
        btn_cancel.setFixedWidth(100)
        btn_cancel.clicked.connect(self.close)
        hbox_btns.addWidget(btn_predict)
        hbox_btns.addWidget(btn_cancel)
        hbox_btns.addStretch()

        lbl_res_title = QLabel("Predicted Response Variables")
        lbl_res_title.setStyleSheet("font-size: 12pt; font-weight: bold; color: #FF0000; margin-top: 10px;")

        self.lbl_result = QLabel("Bond strength, <i>τ</i><sub>u</sub> = --- MPa")
        self.lbl_result.setStyleSheet("font-size: 12pt; margin-top: 5px;")
        self.lbl_result.setFixedHeight(40)

        layout_result.addLayout(hbox_btns)
        layout_result.addWidget(lbl_res_title)
        layout_result.addWidget(self.lbl_result)

        # --- Author Section ---
        layout_result.addSpacing(40)

        # Container: Horizontal layout for authors
        hbox_authors = QHBoxLayout()
        hbox_authors.setSpacing(15)  

        # Helper function: Create individual author layout (Photo + Name link)
        def create_author_widget(img_file, name_text, url):
            vbox = QVBoxLayout()
            vbox.setSpacing(5)

            # 1. Photo
            lbl_img = QLabel()
            lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
            img_path = resource_path(img_file)
            if not os.path.exists(img_path):
                img_path = img_file

            if os.path.exists(img_path):
                pix = QPixmap(img_path)
                pix = pix.scaledToHeight(100, Qt.TransformationMode.SmoothTransformation)
                lbl_img.setPixmap(pix)
            else:
                lbl_img.setText("Photo\nMissing")
                lbl_img.setStyleSheet("border: 1px dashed gray; font-size: 8pt;")
                lbl_img.setFixedSize(80, 100)

            # 2. Name (Hyperlink)
            link_html = f'<a href="{url}" style="color:#003366; text-decoration:none; font-weight:bold;">{name_text}</a>'
            lbl_name = QLabel(link_html)
            lbl_name.setOpenExternalLinks(True)
            lbl_name.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl_name.setStyleSheet("font-size: 10pt;")

            vbox.addWidget(lbl_img, alignment=Qt.AlignmentFlag.AlignCenter)
            vbox.addWidget(lbl_name, alignment=Qt.AlignmentFlag.AlignCenter)

            return vbox

        # Add authors dynamically based on AUTHORS_INFO configuration
        for author in AUTHORS_INFO:
            author_widget = create_author_widget(author['img'], author['name'], author['url'])
            hbox_authors.addLayout(author_widget)

        # Left align the author widgets
        hbox_authors.addStretch()  

        layout_result.addLayout(hbox_authors)

        # --- Citation Note ---
        lbl_citation = QLabel(
            "If you utilize this software for your work, we kindly request that you cite the corresponding paper as a reference.")
        lbl_citation.setWordWrap(True)
        lbl_citation.setStyleSheet("margin-top: 15px; font-size: 9pt; color: #333333;")
        layout_result.addWidget(lbl_citation)

        # Bottom stretch
        layout_result.addStretch()  

        frame_result.setLayout(layout_result)

        bottom_layout.addWidget(self.group_shap, 6)
        bottom_layout.addWidget(frame_result, 4)

    def closeEvent(self, event):
        event.accept()
        sys.exit(0)

    def parts_to_html(self, parts):
        html = "<html>"
        for text, style in parts:
            if style == 'i':
                html += f"<i>{text}</i>"
            elif style == 'sub':
                html += f"<sub>{text}</sub>"
            else:
                html += text
        html += "</html>"
        return html

    def load_resources(self):
        try:
            m_path = resource_path(MODEL_PATH)
            s_path = resource_path(SCALER_PATH)
            if not os.path.exists(m_path): m_path = MODEL_PATH
            if not os.path.exists(s_path): s_path = SCALER_PATH

            if os.path.exists(m_path) and os.path.exists(s_path):
                self.model = joblib.load(m_path)
                self.scaler = joblib.load(s_path)
            else:
                QMessageBox.critical(self, "Error", "Model files (.pkl) not found!")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load model: {str(e)}")

        img_p = resource_path(SHAP_IMAGE_PATH)
        if not os.path.exists(img_p): img_p = SHAP_IMAGE_PATH

        if os.path.exists(img_p):
            pixmap = QPixmap(img_p)
            self.lbl_shap_img.setPixmap(pixmap)
        else:
            self.lbl_shap_img.setText(f"Image not found:\n{img_p}")
            self.lbl_shap_img.setStyleSheet("color: red; background-color: white;")

    def predict(self):
        inputs = []
        try:
            for i, line_edit in enumerate(self.inputs):
                val_str = line_edit.text().strip()
                name = INPUT_FEATURES[i][0]
                min_v = INPUT_FEATURES[i][3]
                max_v = INPUT_FEATURES[i][4]

                if not val_str: 
                    QMessageBox.warning(self, "Input Error", f"Missing value for: {name}")
                    return
                try:
                    val = float(val_str)
                except ValueError:
                    QMessageBox.warning(self, "Input Error", f"Invalid number for: {name}")
                    return

                if val < min_v or val > max_v:
                    reply = QMessageBox.question(self, "Out of Range Warning", 
                                                 f"{name}: {val} is out of the recommended range.\nProceed anyway?",
                                                 QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                    if reply == QMessageBox.StandardButton.No: 
                        return
                
                inputs.append(val)

            if self.model and self.scaler:
                feature_names = self.scaler.feature_names_in_
                input_df = pd.DataFrame([inputs], columns=feature_names)
                input_scaled = self.scaler.transform(input_df)
                input_scaled_df = pd.DataFrame(input_scaled, columns=feature_names)
                prediction = self.model.predict(input_scaled_df)[0]

                self.lbl_result.setText(
                    f"Bond strength, <i>τ</i><sub>u</sub> = <span style='font-size:14pt; font-weight:bold;'>{prediction:.4f}</span> MPa")

        except Exception as e:
            QMessageBox.critical(self, "Execution Error", str(e))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    font = QFont(FONT_FAMILY)
    font.setPointSizeF(FONT_SIZE)
    app.setFont(font)
    window = BondApp()
    window.show()
    sys.exit(app.exec())