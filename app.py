import numpy as np
import gradio as gr


def generate_applicants(n):
    n = int(n)

    names = np.array([f"Applicant {i + 1}" for i in range(n)])

    income = np.random.randint(30000, 150001, size=(n, 1))
    loan = np.random.randint(10000, 200001, size=(n, 1))
    credit = np.random.randint(300, 851, size=(n, 1))
    years = np.random.randint(0, 31, size=(n, 1))

    table = np.column_stack((names, income, loan, credit, years))

    return table, table


def compute_risk(data):
    data = np.array(data)

    names = data[:, 0]
    income = data[:, 1].astype(float)
    loan = data[:, 2].astype(float)
    credit = data[:, 3].astype(float)
    years = data[:, 4].astype(float)

    dti = loan / income

    risk = (
        dti * 0.5
        + ((850 - credit) / 850) * 0.3
        + (1 / (years + 1)) * 0.2
    )

    return names, dti, risk


def financial_metrics(data):
    names, dti, risk = compute_risk(data)

    return np.column_stack((names, dti, risk))


def risk_category(data):
    names, _, risk = compute_risk(data)

    category = np.where(
        risk > 0.7, "High",
        np.where(risk >= 0.4, "Medium", "Low")
    )

    return np.column_stack((names, risk.astype(float), category))


def top_risky_applicants(data, percent):
    percent = float(percent)

    names, _, risk = compute_risk(data)

    idx = np.argsort(risk)[::-1]

    sorted_names = names[idx]
    sorted_risk = risk[idx]

    n = len(sorted_names)
    count = int(np.ceil(n * percent / 100))

    top_names = sorted_names[:count]
    top_risk = sorted_risk[:count]

    return np.column_stack((top_names, top_risk))


with gr.Blocks(title="Bank Loan Risk Analyzer") as demo:

    gr.Markdown("# 🏦 Bank Loan Risk Analyzer")

    data_state = gr.State()

    with gr.Row():
        n_input = gr.Number(value=10, label="Number of Applicants")
        generate_btn = gr.Button("Generate Applicants", variant="primary")

    applicant_table = gr.Dataframe(
        headers=["Applicant", "Income", "Loan", "Credit Score", "Years Employed"],
        interactive=False
    )

    generate_btn.click(
        generate_applicants,
        inputs=n_input,
        outputs=[data_state, applicant_table]
    )

    gr.Markdown("---")

    with gr.Tab("📊 Financial Metrics"):
        metrics_btn = gr.Button("Compute DTI & Risk", variant="primary")
        metrics_output = gr.Dataframe(
            headers=["Applicant", "DTI", "Risk Score"],
            interactive=False
        )
        metrics_btn.click(financial_metrics, inputs=data_state, outputs=metrics_output)

    with gr.Tab("⚠ Risk Category"):
        category_btn = gr.Button("Classify Risk", variant="primary")
        category_output = gr.Dataframe(
            headers=["Applicant", "Risk Score", "Category"],
            interactive=False
        )
        category_btn.click(risk_category, inputs=data_state, outputs=category_output)

    with gr.Tab("🔥 Top Risky Applicants"):
        percent_input = gr.Number(value=20, label="Top % Applicants")
        top_btn = gr.Button("Find Top Risky", variant="primary")
        top_output = gr.Dataframe(
            headers=["Applicant", "Risk Score"],
            interactive=False
        )
        top_btn.click(
            top_risky_applicants,
            inputs=[data_state, percent_input],
            outputs=top_output
        )

demo.launch(theme=gr.themes.Soft())
