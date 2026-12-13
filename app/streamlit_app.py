"""Portfolio Streamlit application for fraud-risk model inference."""

from io import BytesIO
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.helpers import (
    build_csv_template,
    build_review_queue,
    local_explanation,
    score_uploaded_frame,
    summarize_predictions,
)
from src import InputValidationError, load_default_predictor


st.set_page_config(
    page_title="Fraud Risk Review Console",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


APP_CSS = """
<style>
    .stApp {background: #f7f9fc;}
    [data-testid="stHeader"] {background: rgba(247, 249, 252, 0.88);}
    .hero {
        padding: 1.4rem 1.6rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #102a43 0%, #174f73 58%, #1f7a8c 100%);
        color: white;
        margin-bottom: 1rem;
        box-shadow: 0 10px 28px rgba(16, 42, 67, 0.16);
    }
    .hero h1 {margin: 0 0 0.35rem 0; font-size: 2rem; color: white;}
    .hero p {margin: 0; color: #d9edf4;}
    .risk-high, .risk-medium, .risk-low {
        padding: 1rem 1.2rem;
        border-radius: 12px;
        font-weight: 650;
        margin: 0.6rem 0 1rem 0;
    }
    .risk-high {background: #fde8e8; color: #9b1c1c; border-left: 5px solid #e02424;}
    .risk-medium {background: #fff8e1; color: #8a5a00; border-left: 5px solid #f5a623;}
    .risk-low {background: #e7f7ef; color: #146c43; border-left: 5px solid #20a464;}
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e4e9f0;
        padding: 0.85rem 1rem;
        border-radius: 12px;
    }
    .small-note {font-size: 0.88rem; color: #5f6b7a;}
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading and verifying the locked model...")
def get_predictor():
    """Load the verified model once per application process."""

    return load_default_predictor()


@st.cache_resource(show_spinner="Preparing the explanation engine...")
def get_shap_explainer():
    """Create a cached tree explainer for local transaction explanations."""

    import shap

    return shap.TreeExplainer(get_predictor().model)


def dataframe_to_csv_bytes(frame: pd.DataFrame) -> bytes:
    """Serialize a DataFrame for Streamlit downloads."""

    return frame.to_csv(index=False).encode("utf-8")


def render_local_explanation(transaction: dict) -> None:
    """Render a signed SHAP contribution chart for one prediction."""

    predictor = get_predictor()
    prepared = predictor.prepare_features(transaction)
    explanation = local_explanation(get_shap_explainer(), prepared, top_n=10)

    colors = ["#2b6cb0" if value < 0 else "#e45756" for value in explanation["shap_value"]]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.barh(explanation["feature"], explanation["shap_value"], color=colors, alpha=0.9)
    ax.axvline(0, color="#415466", linewidth=1)
    ax.set_title("Strongest local feature contributions", loc="left", weight="bold")
    ax.set_xlabel("SHAP contribution to the fraud score")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.2)
    sns.despine(ax=ax)
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.caption(
        "Red increases the score; blue decreases it. V1–V28 are anonymized PCA "
        "components and must not be assigned unsupported business meanings."
    )
    st.caption("红色提高风险分数，蓝色降低风险分数；V1–V28 是匿名 PCA 主成分。")


def render_single_transaction() -> None:
    """Render the single-transaction scoring workflow."""

    st.subheader("Single transaction · 单笔交易")
    st.write(
        "Enter the raw transaction fields. The application derives `Time_hours` and "
        "`is_zero_amount` using the same locked inference contract used in evaluation."
    )
    st.caption("输入原始交易字段；应用会按照最终模型契约自动生成衍生特征。")

    with st.form("single_transaction_form"):
        primary_left, primary_right = st.columns(2)
        with primary_left:
            time_value = st.number_input(
                "Time — elapsed seconds",
                min_value=0.0,
                value=0.0,
                step=60.0,
                format="%.2f",
            )
        with primary_right:
            amount_value = st.number_input(
                "Amount — transaction amount",
                min_value=0.0,
                value=0.0,
                step=1.0,
                format="%.2f",
            )

        with st.expander("PCA components V1–V28 · PCA 主成分", expanded=False):
            component_columns = st.columns(4)
            component_values = {}
            for index in range(1, 29):
                with component_columns[(index - 1) % 4]:
                    component_values[f"V{index}"] = st.number_input(
                        f"V{index}",
                        value=0.0,
                        step=0.1,
                        format="%.6f",
                        key=f"single_v_{index}",
                    )

        submitted = st.form_submit_button(
            "Evaluate transaction · 评估交易",
            type="primary",
            width="stretch",
        )

    if not submitted:
        st.info("Complete the fields and select Evaluate transaction.")
        return

    transaction = {"Time": time_value, **component_values, "Amount": amount_value}
    try:
        result = get_predictor().predict_one(transaction)
    except (InputValidationError, RuntimeError, ValueError) as error:
        st.error(f"Prediction could not be completed: {error}")
        return

    score_column, threshold_column, decision_column = st.columns(3)
    score_column.metric("Fraud risk score", f"{result['fraud_score']:.4f}")
    threshold_column.metric("Locked threshold", f"{result['decision_threshold']:.4f}")
    decision_column.metric(
        "Review decision",
        "Review" if result["requires_review"] else "No review",
    )

    risk_class = f"risk-{result['risk_level'].lower()}"
    decision_text = (
        "Flagged for manual review · 建议人工审核"
        if result["requires_review"]
        else "Below the review threshold · 低于审核阈值"
    )
    st.markdown(
        f'<div class="{risk_class}">{result["risk_level"]} risk — {decision_text}</div>',
        unsafe_allow_html=True,
    )
    st.warning(
        "The score is a ranking signal, not a calibrated fraud probability or an "
        "automatic payment-rejection decision."
    )

    with st.expander("Explain this score · 解释该分数", expanded=True):
        try:
            render_local_explanation(transaction)
        except Exception as error:
            st.warning(f"The prediction succeeded, but SHAP explanation failed: {error}")


def render_batch_scoring() -> None:
    """Render CSV upload, batch scoring, and result download."""

    st.subheader("Batch CSV scoring · CSV 批量评分")
    st.write(
        "Upload raw transaction rows containing `Time`, `V1`–`V28`, and `Amount`. "
        "Additional metadata columns are preserved, but reserved prediction columns are rejected."
    )
    st.caption("上传原始字段；其他业务标识列会保留，模型输出列名不能预先存在。")

    template = build_csv_template()
    st.download_button(
        "Download input template · 下载输入模板",
        data=dataframe_to_csv_bytes(template),
        file_name="fraud_scoring_template.csv",
        mime="text/csv",
    )
    upload = st.file_uploader("Upload CSV", type=["csv"], accept_multiple_files=False)
    if upload is None:
        return

    try:
        frame = pd.read_csv(BytesIO(upload.getvalue()))
        scored = score_uploaded_frame(get_predictor(), frame)
        summary = summarize_predictions(scored)
    except (pd.errors.ParserError, UnicodeDecodeError, InputValidationError, ValueError) as error:
        st.error(f"The uploaded file could not be scored: {error}")
        return

    metric_columns = st.columns(4)
    metric_columns[0].metric("Transactions", f"{summary['transactions']:,}")
    metric_columns[1].metric("Review alerts", f"{summary['alerts']:,}")
    metric_columns[2].metric("Review rate", f"{summary['review_rate']:.3%}")
    metric_columns[3].metric("Maximum score", f"{summary['maximum_score']:.4f}")

    chart_left, chart_right = st.columns([1.6, 1])
    with chart_left:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        sns.histplot(scored["fraud_score"], bins=35, color="#2878b5", ax=ax)
        ax.axvline(
            get_predictor().threshold,
            color="#d62728",
            linestyle="--",
            label="Locked review threshold",
        )
        ax.set_title("Batch risk-score distribution", loc="left", weight="bold")
        ax.set_xlabel("Fraud risk score")
        ax.set_ylabel("Transactions")
        ax.legend(frameon=False)
        sns.despine(ax=ax)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    with chart_right:
        risk_counts = scored["risk_level"].value_counts().reindex(
            ["Low", "Medium", "High"], fill_value=0
        )
        st.write("Risk-band counts")
        st.bar_chart(risk_counts, color="#1f7a8c")

    review_queue = build_review_queue(scored)
    st.write("Highest-scoring transactions")
    preview = scored.sort_values("fraud_score", ascending=False).head(100)
    st.dataframe(preview, width="stretch", hide_index=True)
    st.caption(
        "Download the model-flagged review queue for investigation, or retain the "
        "complete scored batch for audit and threshold analysis. · "
        "优先下载模型标记的待审核交易；全量评分结果用于审计和阈值分析。"
    )
    review_download, all_download = st.columns(2)
    with review_download:
        st.download_button(
            f"Download review queue ({len(review_queue):,}) · 下载待审核交易",
            data=dataframe_to_csv_bytes(review_queue),
            file_name="fraud_review_queue.csv",
            mime="text/csv",
            type="primary",
            disabled=review_queue.empty,
            width="stretch",
        )
    with all_download:
        st.download_button(
            f"Download all scored results ({len(scored):,}) · 下载全部评分结果",
            data=dataframe_to_csv_bytes(scored),
            file_name="fraud_scored_transactions.csv",
            mime="text/csv",
            width="stretch",
        )


def render_model_card() -> None:
    """Render model scope, locked metrics, and known limitations."""

    predictor = get_predictor()
    metrics = predictor.final_metadata["test_metrics"]
    st.subheader("Model card · 模型说明")
    st.write(
        "The deployed artifact is the model selected and thresholded on validation data "
        "before the held-out test set was accessed."
    )
    st.caption("模型和阈值在查看最终测试集之前已经通过验证集锁定。")

    columns = st.columns(5)
    columns[0].metric("PR-AUC", f"{metrics['PR_AUC']:.4f}")
    columns[1].metric("Precision", f"{metrics['Precision']:.2%}")
    columns[2].metric("Recall", f"{metrics['Recall']:.2%}")
    columns[3].metric("F1", f"{metrics['F1']:.4f}")
    columns[4].metric("Review rate", f"{metrics['Review_rate']:.3%}")

    st.markdown(
        f"""
        **Model:** `{predictor.model_name}`  
        **Locked threshold:** `{predictor.threshold:.6f}`  
        **Expected raw fields:** `Time`, `V1`–`V28`, `Amount`  
        **Model features:** `V1`–`V28`, `Time_hours`, `Amount`, `is_zero_amount`
        """
    )
    st.warning(
        "Temporal stability is the main known risk: Q4 PR-AUC and recall were lower than "
        "the first three test windows. Production use would require drift monitoring, "
        "label-delayed performance monitoring, and periodic review."
    )
    st.info(
        "V1–V28 are anonymized PCA components. This application can explain their "
        "statistical influence but cannot attach unsupported business meanings to them."
    )


def render_sidebar() -> None:
    """Render persistent operational context and safeguards."""

    predictor = get_predictor()
    with st.sidebar:
        st.markdown("### Model status")
        st.success("Verified and locked")
        st.write(f"**Model:** {predictor.model_name}")
        st.write(f"**Threshold:** {predictor.threshold:.6f}")
        st.divider()
        st.markdown("### Intended use")
        st.write("Risk ranking and manual-review prioritization.")
        st.markdown("### Not intended for")
        st.write("Automatic payment rejection or real banking decisions.")
        st.divider()
        st.caption("Portfolio demonstration using the public ULB credit-card dataset.")


def main() -> None:
    """Run the Streamlit application."""

    st.markdown(
        """
        <div class="hero">
            <h1>Fraud Risk Review Console</h1>
            <p>Verified model inference, batch triage, and local explanations · 欺诈风险评分与审核辅助</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_sidebar()
    single_tab, batch_tab, model_tab = st.tabs(
        [
            "Single transaction · 单笔交易",
            "Batch scoring · 批量评分",
            "Model card · 模型说明",
        ]
    )
    with single_tab:
        render_single_transaction()
    with batch_tab:
        render_batch_scoring()
    with model_tab:
        render_model_card()


if __name__ == "__main__":
    main()
