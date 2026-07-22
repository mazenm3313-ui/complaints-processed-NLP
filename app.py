import gradio as gr
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==========================================
# Load Model
# ==========================================

MODEL_PATH = "best_distilbert"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()

# ==========================================
# Classes
# ==========================================

classes = [
    "💳 Credit Card",
    "📊 Credit Reporting",
    "📞 Debt Collection",
    "🏠 Mortgages & Loans",
    "🏦 Retail Banking"
]

MODEL_NAME = "DistilBERT"
MODEL_ACC = "89.00%"
MODEL_TYPE = "Fine-Tuned Transformer"

# ==========================================
# Prediction
# ==========================================

def predict(text):

    if text.strip() == "":
        return (
            "Please enter a complaint.",
            "0%",
            {}
        )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=1)

    confidence, pred = torch.max(probs, dim=1)

    prediction = classes[pred.item()]

    confidence = f"{confidence.item()*100:.2f}%"

    scores = {
        classes[i]: float(probs[0][i])
        for i in range(len(classes))
    }

    return prediction, confidence, scores

# ==========================================
# Modern Theme
# ==========================================

theme = gr.themes.Soft().set(
    block_radius="18px",
    block_shadow="0 10px 25px rgba(0,0,0,.08)",
    button_primary_background_fill="#1565C0",
    button_primary_background_fill_hover="#0D47A1"
)

# ==========================================
# CSS
# ==========================================

css = """
body{
    background:#F4F7FC;
}

.gradio-container{
    max-width:1450px !important;
    margin:auto !important;
    padding:25px;
}

footer{
    display:none;
}

.card{
    background:white;
    padding:25px;
    border-radius:20px;
    box-shadow:0 10px 25px rgba(0,0,0,.08);
    transition:.3s;
}

.card:hover{
    transform:translateY(-5px);
}

.header{
    background:linear-gradient(135deg,#1565C0,#42A5F5);
    border-radius:22px;
    padding:40px;
    text-align:center;
    color:white;
    box-shadow:0 12px 30px rgba(0,0,0,.15);
    margin-bottom:25px;
}

.info{
    background:white;
    padding:25px;
    border-radius:20px;
    text-align:center;
    box-shadow:0 8px 18px rgba(0,0,0,.08);
}

.info h1, .info h2, .info h3{
    color:#1A2130 !important;
    opacity:1 !important;
}

.info h1{
    font-size:24px !important;
}

.info h2{
    font-size:28px !important;
}

.info h3{
    font-size:26px !important;
}

.info p{
    color:#5A6472 !important;
    opacity:1 !important;
    font-size:18px !important;
}

textarea{
    font-size:18px !important;
}

#predict{
    height:60px;
    font-size:20px;
    font-weight:bold;
}

#clear{
    height:60px;
    font-size:20px;
}
"""

# ==========================================
# UI
# ==========================================

with gr.Blocks(
    theme=theme,
    css=css,
    title="Financial Complaint Classification"
) as demo:

    gr.HTML("""
    <div class="header">
        <h1 style="font-size:42px;">
            🏦 Financial Complaint Classification
        </h1>
        <p style="font-size:20px;">
            Fine-Tuned DistilBERT using Hugging Face Transformers
        </p>
    </div>
    """)

    with gr.Row():
        gr.HTML(f"""
        <div class="info">
            <h3>🎯 Accuracy</h3>
            <h1 style="color:#1565C0;">{MODEL_ACC}</h1>
        </div>
        """)

        gr.HTML(f"""
        <div class="info">
            <h3>🧠 Model</h3>
            <h2 style="color:#1565C0;">{MODEL_NAME}</h2>
        </div>
        """)

        gr.HTML(f"""
        <div class="info">
            <h3>⚙️ Type</h3>
            <h2 style="color:#1565C0;">{MODEL_TYPE}</h2>
        </div>
        """)

    gr.Markdown("")

    with gr.Row(equal_height=True):

        # ==========================
        # Left
        # ==========================

        with gr.Column(scale=7):

            gr.Markdown("## 📝 Complaint")

            complaint = gr.Textbox(
                placeholder="Describe the customer's complaint...",
                lines=15,
                show_label=False
            )

            with gr.Row():
                predict_btn = gr.Button(
                    "🔍 Analyze Complaint",
                    variant="primary",
                    elem_id="predict"
                )

                clear_btn = gr.Button(
                    "🗑 Clear",
                    elem_id="clear"
                )

        # ==========================
        # Right
        # ==========================

        with gr.Column(scale=5):

            gr.Markdown("## 🎯 Prediction")

            prediction = gr.Textbox(
                label="Predicted Category",
                interactive=False
            )

            confidence = gr.Textbox(
                label="Confidence",
                interactive=False
            )

            chart = gr.Label(
                label="Probability Distribution",
                num_top_classes=5
            )

            gr.Markdown("## 💡 Example Complaints")

            gr.Examples(
                examples=[
                    ["I found unauthorized charges on my credit card."],
                    ["My mortgage payment was processed incorrectly."],
                    ["Debt collectors keep calling every day."],
                    ["My bank closed my checking account."],
                    ["Incorrect information appears on my credit report."]
                ],
                inputs=complaint
            )

    predict_btn.click(
        fn=predict,
        inputs=complaint,
        outputs=[prediction, confidence, chart]
    )

    clear_btn.click(
        fn=lambda: ("", "", {}),
        outputs=[complaint, prediction, confidence]
    )

if __name__ == "__main__":
    demo.launch()