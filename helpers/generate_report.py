#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate a Greek PDF report for the Pet Classification project.
Uses fpdf2 with Arial (Greek-capable TrueType font).
Target: 5-8 pages including images.
"""

import os
from fpdf import FPDF

# ── paths ──────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
IMG = {
    "samples":       os.path.join(BASE, "samples_visualization.png"),
    "unet_curves":   os.path.join(BASE, "unet_training_curves.png"),
    "unet_cm":       os.path.join(BASE, "unet_confusion_matrix.png"),
    "unet_seg":      os.path.join(BASE, "unet_segmentation_qualitative.png"),
    "bof_curves":    os.path.join(BASE, "bof_mlp_training_curves.png"),
    "bof_cm":        os.path.join(BASE, "bof_confusion_matrix.png"),
    "bg_vis":        os.path.join(BASE, "background_replacement_vis.png"),
    "cnn_bg_cm":     os.path.join(BASE, "cnn_bg_replaced_cm.png"),
    "bof_bg_cm":     os.path.join(BASE, "bof_bg_replaced_cm.png"),
    "fg_cm":         os.path.join(BASE, "fg_vocab_confusion_matrices.png"),
    "final_seg":     os.path.join(BASE, "final_segmentation_examples.png"),
}
OUT = os.path.join(BASE, "report_pet_classification.pdf")

FONT_DIR = "C:/Windows/Fonts"


class GreekPDF(FPDF):
    """Custom PDF with Greek header/footer."""

    def __init__(self):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.add_font("Arial", "",  os.path.join(FONT_DIR, "arial.ttf"))
        self.add_font("Arial", "B", os.path.join(FONT_DIR, "arialbd.ttf"))
        self.add_font("Arial", "I", os.path.join(FONT_DIR, "ariali.ttf"))
        self.add_font("Arial", "BI", os.path.join(FONT_DIR, "arialbi.ttf"))
        self.set_auto_page_break(auto=True, margin=18)

    def header(self):
        if self.page_no() == 1:
            return  # no header on title page
        self.set_font("Arial", "I", 7)
        self.set_text_color(130, 130, 130)
        self.cell(0, 5,
                  "Υπολογιστική Όραση 2025 -- Ταξινόμηση Κατοικιδίων  |  Β. Φούτρης 111520202000231",
                  align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(180, 180, 180)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(2)

    def footer(self):
        self.set_y(-13)
        self.set_font("Arial", "I", 7)
        self.set_text_color(130, 130, 130)
        self.cell(0, 8, f"Σελίδα {self.page_no()}/{{nb}}", align="C")

    # ── helpers ────────────────────────────────────────────────────────
    def section_title(self, num, title):
        self.set_font("Arial", "B", 12)
        self.set_text_color(20, 60, 120)
        self.ln(2)
        self.cell(0, 7, f"{num}. {title}", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(20, 60, 120)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(2)
        self.set_text_color(0, 0, 0)

    def sub(self, label):
        self.set_font("Arial", "B", 10)
        self.set_text_color(40, 90, 160)
        self.ln(1)
        self.cell(0, 6, label, new_x="LMARGIN", new_y="NEXT")
        self.ln(0.5)
        self.set_text_color(0, 0, 0)

    def body(self, txt):
        self.set_font("Arial", "", 9)
        self.multi_cell(0, 4.6, txt)
        self.ln(1)

    def body_bold(self, txt):
        self.set_font("Arial", "B", 9)
        self.multi_cell(0, 4.6, txt)
        self.ln(0.5)

    def img(self, key, caption, w=150):
        path = IMG.get(key)
        if path and os.path.isfile(path):
            if self.get_y() + 55 > 275:
                self.add_page()
            x = (210 - w) / 2
            self.image(path, x=x, w=w)
            self.set_font("Arial", "I", 7)
            self.set_text_color(90, 90, 90)
            self.ln(0.5)
            self.cell(0, 4, caption, align="C", new_x="LMARGIN", new_y="NEXT")
            self.set_text_color(0, 0, 0)
            self.ln(2)

    def bullet(self, text):
        self.set_font("Arial", "", 9)
        self.cell(5, 4.6, "-")
        self.multi_cell(0, 4.6, text)
        self.ln(0.3)

    def trow(self, cells, bold=False, fill=False):
        style = "B" if bold else ""
        self.set_font("Arial", style, 8)
        if fill:
            self.set_fill_color(225, 235, 248)
        col_w = 190 / len(cells)
        for c in cells:
            self.cell(col_w, 5.5, str(c), border=1, align="C", fill=fill)
        self.ln()


def build_report():
    pdf = GreekPDF()
    pdf.alias_nb_pages()

    # ══════════════════════════════════════════════════════════════
    # TITLE PAGE (compact - half page then intro starts)
    # ══════════════════════════════════════════════════════════════
    pdf.add_page()
    pdf.ln(22)
    pdf.set_font("Arial", "B", 20)
    pdf.set_text_color(20, 60, 120)
    pdf.cell(0, 11, "Ταξινόμηση Κατοικιδίων με Νευρωνικά", align="C",
             new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 11, "Δίκτυα και Παραδοσιακές Μεθόδους", align="C",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Arial", "I", 11)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 7, "Υπολογιστική Όραση -- Εαρινό Εξάμηνο 2025", align="C",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)
    pdf.set_font("Arial", "B", 13)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 7, "ΒΑΣΙΛΕΙΟΣ ΦΟΥΤΡΗΣ", align="C",
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 7, "Αριθμός Μητρώου: 111520202000231", align="C",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Arial", "", 9)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 5, "Oxford-IIIT Pet Dataset  |  6 φυλές  |  U-Net CNN  |  SIFT + BoF + MLP",
             align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(8)

    # ══════════════════════════════════════════════════════════════
    # 1. ΕΙΣΑΓΩΓΗ  (starts on page 1)
    # ══════════════════════════════════════════════════════════════
    pdf.section_title("1", "Εισαγωγή")

    pdf.body(
        "Η παρούσα εργασία εξετάζει το πρόβλημα της αυτόματης ταξινόμησης φυλών κατοικιδίων "
        "ζώων χρησιμοποιώντας εικόνες από το Oxford-IIIT Pet Dataset. Εστιάζουμε σε 6 φυλές: "
        "Abyssinian, Bengal, Birman, Boxer, English Cocker Spaniel και German Shorthaired. "
        "Στόχος είναι η σύγκριση μίας νευρωνικής προσέγγισης (U-Net CNN με διπλή κεφαλή "
        "κατάτμησης/ταξινόμησης) με μία παραδοσιακή μέθοδο (SIFT + Bag-of-Features + MLP), "
        "καθώς και η διερεύνηση της ευρωστίας των μοντέλων σε αλλαγές φόντου."
    )

    pdf.sub("1.1 Σχεδιαστικές Επιλογές")
    pdf.body(
        "Για τη νευρωνική προσέγγιση επιλέξαμε U-Net με dual-head: μία κεφαλή κατάτμησης "
        "και μία ταξινόμησης. Η κοινή εκπαίδευση (multi-task learning) επιτρέπει στο δίκτυο "
        "να μαθαίνει ταυτόχρονα εντοπισμό και αναγνώριση, λειτουργώντας ως regularization. "
        "Για την παραδοσιακή μέθοδο χρησιμοποιήσαμε SIFT descriptors, Bag-of-Features μέσω "
        "K-means, και MLP ταξινόμηση -- μία κλασική αλυσίδα υπολογιστικής όρασης. "
        "Επιπλέον, σχεδιάσαμε πειράματα αντικατάστασης φόντου (ερώτημα γ) και "
        "foreground-guided vocabulary (ερώτημα δ) για ανάλυση ευρωστίας."
    )

    pdf.sub("1.2 Σύνολο Δεδομένων")
    pdf.body(
        "Από το Oxford-IIIT Pet Dataset (37 φυλές) φιλτράραμε 6 φυλές (3 γάτες, 3 σκύλοι). "
        "Διαχωρισμός: 476 εικόνες εκπαίδευσης (80%), 120 επικύρωσης (20%), 597 ελέγχου. "
        "Κάθε εικόνα συνοδεύεται από μάσκα κατάτμησης (φόντο=0, κατοικίδιο=1, σύνορα=3)."
    )

    pdf.img("samples", "Εικόνα 1: Δείγματα εκπαίδευσης με μάσκες κατάτμησης.", w=145)

    # ══════════════════════════════════════════════════════════════
    # 2. ΜΕΘΟΔΟΛΟΓΙΑ
    # ══════════════════════════════════════════════════════════════
    pdf.section_title("2", "Μεθοδολογία")

    pdf.sub("2.1 Ερώτημα (α): U-Net CNN με Διπλή Κεφαλή")
    pdf.body(
        "Η αρχιτεκτονική DualHeadUNet (1.949.864 παράμετροι) αποτελείται από 3 επίπεδα "
        "κωδικοποίησης (32/64/128 φίλτρα) με ConvBlocks (Conv2d-BN-ReLU-Conv2d-BN-ReLU-Dropout2d), "
        "bottleneck 256 καναλιών, 3 επίπεδα αποκωδικοποίησης με skip connections, κεφαλή "
        "κατάτμησης (Conv2d 32->2) και κεφαλή ταξινόμησης (AdaptiveAvgPool->FC 256->6). "
        "Απώλεια: L = l*CE_seg + CE_cls, όπου l ελέγχει την ισορροπία μεταξύ κατάτμησης "
        "και ταξινόμησης. Δοκιμάσαμε l = 0.5, 1.0, 2.0."
    )
    pdf.body_bold("Πρωτόκολλο εκπαίδευσης:")
    pdf.bullet("Adam (lr=0.001, wd=1e-4), ReduceLROnPlateau (factor=0.5, patience=3)")
    pdf.bullet("Batch=16, epochs=30, early stopping patience=5, dropout=0.2")
    pdf.bullet("Εικόνες 256x256, κανονικοποίηση ImageNet, 50% οριζόντια αναστροφή")
    pdf.bullet("Αξιολόγηση: CCR και mIoU ανά εποχή στο validation, τελική στο test set")

    pdf.sub("2.2 Ερώτημα (β): SIFT + Bag-of-Features + MLP")
    pdf.body(
        "Εξαγωγή SIFT descriptors (128-D, nfeatures=500), δημιουργία οπτικού λεξιλογίου "
        "μέσω K-means (M=40.000 δείγματα, K = 300/400/500), κωδικοποίηση σε L1-κανονικοποιημένο "
        "BoF ιστόγραμμα, ταξινόμηση MLP (K->256->128->6, dropout=0.3). "
        "Εκπαίδευση: Adam (lr=0.001), batch=32, epochs=30, early stopping patience=5."
    )

    pdf.sub("2.3 Ερώτημα (γ): Αντικατάσταση Φόντου")
    pdf.body(
        "Εξαγωγή προσκηνίου μέσω μάσκας κατάτμησης, αντικατάσταση φόντου με θόρυβο χαμηλής "
        "συχνότητας (uniform -> Gaussian blur 51x51, s=15). Επαναξιολόγηση και των δύο "
        "μοντέλων στις τροποποιημένες εικόνες ελέγχου για μέτρηση εξάρτησης από το φόντο."
    )

    pdf.sub("2.4 Ερώτημα (δ): Λεξιλόγιο Προσκηνίου")
    pdf.body(
        "Δύο παραλλαγές: V1 -- λεξιλόγιο από foreground SIFT, ιστογράμματα από όλα τα "
        "descriptors. V2 -- foreground descriptors τόσο για λεξιλόγιο όσο και για "
        "ιστογράμματα εκπαίδευσης. K=500, M_fg=40.000 και στις δύο."
    )

    # ══════════════════════════════════════════════════════════════
    # 3. ΑΠΟΤΕΛΕΣΜΑΤΑ
    # ══════════════════════════════════════════════════════════════
    pdf.section_title("3", "Αποτελέσματα και Συζήτηση")

    pdf.sub("3.1 U-Net CNN (Ερώτημα α)")

    pdf.trow(["Παράμετρος l", "Val Accuracy", "Test CCR", "Test mIoU"], bold=True, fill=True)
    pdf.trow(["0.5", "~0.40", "--", "--"])
    pdf.trow(["1.0", "~0.42", "--", "--"])
    pdf.trow(["2.0 (best)", "0.4583", "0.4583", "0.6871"], fill=True)
    pdf.ln(1)

    pdf.body(
        "Βέλτιστο l=2.0: CCR 45,83%, mIoU 68,71% (φόντο 74,77%, προσκήνιο 62,65%). "
        "Η μεγαλύτερη έμφαση στην κατάτμηση βοηθά και την ταξινόμηση (auxiliary task effect). "
        "Η σχετικά χαμηλή ακρίβεια οφείλεται στο μικρό training set (476 εικόνες) και "
        "στην εκπαίδευση from scratch χωρίς pretrained backbone."
    )

    pdf.img("unet_curves", "Εικόνα 2: Καμπύλες εκπαίδευσης U-Net (l = 0.5, 1.0, 2.0).", w=150)
    pdf.img("unet_cm", "Εικόνα 3: Confusion matrix U-Net στο test set.", w=100)
    pdf.img("unet_seg", "Εικόνα 4: Ποιοτικά αποτελέσματα κατάτμησης U-Net.", w=150)

    pdf.sub("3.2 BoF + MLP (Ερώτημα β)")

    pdf.trow(["K", "Val Accuracy", "Test CCR"], bold=True, fill=True)
    pdf.trow(["300", "0.2167", "--"])
    pdf.trow(["400", "0.2750", "--"])
    pdf.trow(["500 (best)", "0.3333", "0.2614"], fill=True)
    pdf.ln(1)

    pdf.body(
        "Η BoF+MLP πετυχαίνει 26,14% στο test (K=500). Η χαμηλότερη επίδοση έναντι του "
        "U-Net οφείλεται στο ότι οι SIFT descriptors δεν μαθαίνουν ιεραρχικές αναπαραστάσεις. "
        "Ωστόσο η μέθοδος είναι ερμηνεύσιμη και δεν απαιτεί GPU."
    )

    pdf.img("bof_curves", "Εικόνα 5: Καμπύλες εκπαίδευσης BoF+MLP (K = 300, 400, 500).", w=150)
    pdf.img("bof_cm", "Εικόνα 6: Confusion matrix BoF+MLP (K=500).", w=100)

    pdf.sub("3.3 Ευρωστία σε Αλλαγή Φόντου (Ερώτημα γ)")

    pdf.trow(["Μέθοδος", "Αρχικό CCR", "Με θόρυβο", "Πτώση"], bold=True, fill=True)
    pdf.trow(["U-Net CNN", "0.4583", "0.4265", "3,18%"])
    pdf.trow(["BoF+MLP", "0.2614", "0.1942", "6,72%"])
    pdf.ln(1)

    pdf.body(
        "Το CNN είναι πιο ανθεκτικό στην αλλαγή φόντου (πτώση 3,18%) σε σχέση με τη BoF "
        "(πτώση 6,72%), η οποία βασίζεται περισσότερο σε background context features."
    )

    pdf.img("bg_vis", "Εικόνα 7: Αντικατάσταση φόντου -- αρχικές vs τροποποιημένες εικόνες.", w=150)
    pdf.img("cnn_bg_cm", "Εικόνα 8: U-Net confusion matrix με αλλαγμένο φόντο.", w=100)
    pdf.img("bof_bg_cm", "Εικόνα 9: BoF+MLP confusion matrix με αλλαγμένο φόντο.", w=100)

    pdf.sub("3.4 Λεξιλόγιο Προσκηνίου (Ερώτημα δ)")

    pdf.trow(["Παραλλαγή", "Val Acc", "Test CCR"], bold=True, fill=True)
    pdf.trow(["Standard BoF (K=500)", "0.3333", "0.2614"])
    pdf.trow(["V1 (FG vocab, all SIFT)", "0.1750", "0.1560"])
    pdf.trow(["V2 (FG vocab+train)", "0.3167", "0.2048"])
    pdf.ln(1)

    pdf.body(
        "Η foreground-guided vocabulary δεν βελτίωσε την επίδοση (V1: 15,60%, V2: 20,48% "
        "vs 26,14%). Αυτό υποδηλώνει ότι τα χαρακτηριστικά φόντου παρέχουν χρήσιμες "
        "πληροφορίες πλαισίου, και η αφαίρεσή τους μειώνει τον πληροφοριακό πλούτο."
    )

    pdf.img("fg_cm", "Εικόνα 10: Confusion matrices V1 και V2.", w=150)

    # ── Discussion ──
    pdf.sub("3.5 Συζήτηση")

    pdf.body_bold("Τι λειτούργησε καλά:")
    pdf.bullet("Dual-head U-Net: αξιοπρεπής κατάτμηση (mIoU 68,71%) και ταξινόμηση σε ένα μοντέλο.")
    pdf.bullet("l=2.0 (έμφαση κατάτμησης) βελτίωσε και την ταξινόμηση -- auxiliary task effect.")
    pdf.bullet("Η αντικατάσταση φόντου αποκάλυψε σαφείς διαφορές ευρωστίας CNN vs BoF.")

    pdf.body_bold("Τι δεν λειτούργησε:")
    pdf.bullet("CCR 45,83% (CNN) χαμηλό -- μικρό dataset, χωρίς pretrained backbone.")
    pdf.bullet("FG vocabulary (ερ. δ) υποβάθμισε την επίδοση αντί να τη βελτιώσει.")

    # ── Hyperparameters summary table ──
    pdf.sub("3.6 Βέλτιστες Υπερπαράμετροι")

    pdf.body_bold("U-Net CNN:")
    pdf.trow(["l", "LR", "WD", "Dropout", "Batch", "Patience", "Scheduler"], bold=True, fill=True)
    pdf.trow(["2.0", "0.001", "1e-4", "0.2", "16", "5", "RLRoP(0.5,3)"])
    pdf.ln(1)

    pdf.body_bold("BoF + MLP:")
    pdf.trow(["K", "M", "nfeatures", "Hidden", "Dropout", "LR", "Batch"], bold=True, fill=True)
    pdf.trow(["500", "40000", "500", "256->128", "0.3", "0.001", "32"])
    pdf.ln(2)

    # ══════════════════════════════════════════════════════════════
    # Segmentation qualitative
    # ══════════════════════════════════════════════════════════════
    pdf.img("final_seg",
            "Εικόνα 11: Τελικά παραδείγματα κατάτμησης (αρχική, ground truth, πρόβλεψη).", w=150)

    # ══════════════════════════════════════════════════════════════
    # 4. ΣΥΜΠΕΡΑΣΜΑΤΑ
    # ══════════════════════════════════════════════════════════════
    pdf.section_title("4", "Συμπεράσματα")

    pdf.body(
        "Υλοποιήσαμε και συγκρίναμε δύο προσεγγίσεις ταξινόμησης κατοικιδίων: U-Net CNN "
        "με διπλή κεφαλή και SIFT + BoF + MLP. Τα κύρια συμπεράσματα:"
    )

    pdf.bullet(
        "Το U-Net (CCR 45,83%) υπερτερεί σημαντικά της BoF (26,14%) χάρη στις "
        "ιεραρχικές αναπαραστάσεις που μαθαίνει."
    )
    pdf.bullet(
        "Η multi-task εκπαίδευση (l=2.0) ωφελεί και τις δύο εργασίες -- η κατάτμηση "
        "λειτουργεί ως auxiliary task."
    )
    pdf.bullet(
        "Το CNN βασίζεται λιγότερο στο φόντο (πτώση 3,18%) σε σύγκριση με τη BoF (6,72%)."
    )
    pdf.bullet(
        "Η foreground-guided vocabulary δεν βελτίωσε τη BoF -- τα χαρακτηριστικά φόντου "
        "βοηθούν στην ταξινόμηση."
    )

    pdf.body_bold("Περιορισμοί:")
    pdf.body(
        "Βασικός περιορισμός είναι το μικρό σύνολο εκπαίδευσης (~80 εικόνες/φυλή). "
        "Transfer learning (π.χ. ResNet pretrained σε ImageNet), εξελιγμένο data "
        "augmentation (mixup, CutMix) και soft assignment στη BoF (Fisher Vectors, VLAD) "
        "θα μπορούσαν να βελτιώσουν σημαντικά τα αποτελέσματα. Συνολικά, η εργασία "
        "επιβεβαιώνει την υπεροχή των βαθιών δικτύων έναντι παραδοσιακών μεθόδων, "
        "ακόμη και με περιορισμένα δεδομένα."
    )

    # ── Save ──
    pdf.output(OUT)
    print(f"Report saved to: {OUT}")
    print(f"Total pages: {pdf.pages_count}")


if __name__ == "__main__":
    build_report()
