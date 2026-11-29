from io import BytesIO
from pathlib import Path
import pickle

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_PATH = PROJECT_ROOT / "models" / "model_artifacts.pickle"
EDA_DIR = PROJECT_ROOT / "eda"

DEFAULT_RAW_COLUMNS = [
    "name", "year", "km_driven", "fuel", "seller_type", "transmission",
    "owner", "mileage", "engine", "max_power", "torque", "seats",
]
ORANGE = "#ff5432"
CYAN = "#2cc9ff"
NAVY = "#11232f"
SURFACE = "#182b36"
TEXT = "#ede9e8"
MUTED = "#a8b6bd"
GRID = "#334852"

st.set_page_config(
    page_title="Car Price Lab",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner=False)
def load_artifact(path: str):
    with open(path, "rb") as file:
        return pickle.load(file)


@st.cache_data(show_spinner=False)
def load_csv_path(path: str):
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_table(path: str):
    file_path = Path(path)
    return pd.read_csv(file_path) if file_path.exists() else pd.DataFrame()


def read_uploaded_csv(uploaded_file):
    content = uploaded_file.getvalue()
    errors = []
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return pd.read_csv(
                BytesIO(content), encoding=encoding, sep=None, engine="python"
            )
        except (UnicodeDecodeError, pd.errors.ParserError) as error:
            errors.append(str(error))
    raise ValueError("Не удалось прочитать CSV. Проверьте кодировку и разделитель.")


def validate_input(df, raw_columns):
    missing = [column for column in raw_columns if column not in df.columns]
    if missing:
        raise ValueError("В файле нет обязательных столбцов: " + ", ".join(missing))
    if df.empty:
        raise ValueError("CSV не содержит ни одного объекта.")


def preprocess_technical_features(df):
    df = df.copy()
    for column in ["mileage", "engine", "max_power"]:
        df[column] = pd.to_numeric(
            df[column].astype("string").str.extract(
                r"(\d+(?:\.\d+)?)", expand=False
            ),
            errors="coerce",
        )

    df.loc[df["mileage"] <= 0, "mileage"] = np.nan
    df.loc[df["engine"] <= 0, "engine"] = np.nan
    df.loc[df["max_power"] <= 0, "max_power"] = np.nan

    torque_string = (
        df["torque"].astype("string").str.lower()
        .str.replace(",", "", regex=False)
        .str.replace(" at ", "@", regex=False)
    )
    is_kgm = (
        torque_string.str.contains("kgm", na=False)
        & ~torque_string.str.contains("nm", na=False)
    )
    parts = torque_string.str.split("@", n=1)
    df["torque"] = pd.to_numeric(
        parts.str[0].str.extract(r"(\d+(?:\.\d+)?)", expand=False),
        errors="coerce",
    ).astype(float)
    df.loc[is_kgm.fillna(False), "torque"] *= 9.80665

    rpm_string = (
        parts.str[1]
        .str.replace("±", "+/-", regex=False)
        .str.split(r"\+\s*/\s*-", n=1, regex=True)
        .str[0]
    )
    rpm_numbers = rpm_string.str.findall(r"\d+(?:\.\d+)?")
    df["max_torque_rpm"] = pd.to_numeric(rpm_numbers.str[-1], errors="coerce")
    return df


def fill_na(df, medians):
    df_filled = df.copy()
    medians = pd.Series(medians)
    for column in medians.index:
        df_filled[column] = df_filled[column].fillna(medians[column])
    return df_filled


def extract_brand(X):
    X = X.copy()
    X["name"] = (
        X["name"].astype("string").str.strip()
        .str.split(r"\s+", regex=True).str[0]
        .str.lower().fillna("unknown")
    )
    return X


def preprocess_raw(df, artifact):
    raw_columns = artifact.get("raw_feature_columns", DEFAULT_RAW_COLUMNS)
    validate_input(df, raw_columns)
    X = df.loc[:, list(raw_columns)].copy()

    for column in ["year", "km_driven"]:
        X[column] = pd.to_numeric(X[column], errors="coerce")
    invalid_numeric = X[["year", "km_driven"]].isna().any(axis=1)
    if invalid_numeric.any():
        rows = X.index[invalid_numeric].tolist()
        raise ValueError(f"Некорректные year/km_driven в строках: {rows}")
    if (X["year"] <= 0).any() or (X["km_driven"] < 0).any():
        raise ValueError("year должен быть положительным, km_driven неотрицательным.")

    X = preprocess_technical_features(X)
    X = fill_na(X, pd.Series(artifact["train_medians"]))
    for column in ["engine", "seats"]:
        X[column] = X[column].astype(int)
    for column in ["fuel", "seller_type", "transmission", "owner"]:
        X[column] = X[column].fillna("unknown").astype(str)
    return extract_brand(X)


def make_engineered_features(X, reference_year):
    X = X.copy()
    X["age"] = reference_year - X["year"]
    X["age_squared"] = X["age"] ** 2
    X["log_km_driven"] = np.log1p(X["km_driven"])
    X["km_per_year"] = X["km_driven"] / (X["age"] + 1).clip(lower=1)
    X["power_per_liter"] = X["max_power"] / (X["engine"] / 1000)
    X["torque_per_liter"] = X["torque"] / (X["engine"] / 1000)
    is_gas = X["fuel"].isin(["CNG", "LPG"])
    X["mileage_kmpl"] = X["mileage"].where(~is_gas, 0.0)
    X["mileage_kmkg"] = X["mileage"].where(is_gas, 0.0)
    X = X.drop(columns=["year", "mileage"])

    numeric = X.select_dtypes(include=np.number)
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("После обработки появились некорректные числовые значения.")
    return X


def prepare_inference_features(raw_df, artifact):
    X = preprocess_raw(raw_df, artifact)
    return make_engineered_features(X, artifact["reference_year"])


def predict_prices(df, artifact):
    features = prepare_inference_features(df, artifact)
    model = artifact["model"]
    predictions = np.asarray(model.predict(features), dtype=float).ravel()

    if artifact.get("target_transform") == "log1p_expm1" and not hasattr(
        model, "inverse_func"
    ):
        predictions = np.expm1(predictions)
    if not np.isfinite(predictions).all():
        raise ValueError("Модель вернула некорректные значения.")
    return predictions


def category_options(artifact):
    fallback = {
        "name": ["maruti", "hyundai", "honda", "toyota", "ford", "tata"],
        "fuel": ["Petrol", "Diesel", "CNG", "LPG"],
        "seller_type": ["Individual", "Dealer", "Trustmark Dealer"],
        "transmission": ["Manual", "Automatic"],
        "owner": [
            "First Owner", "Second Owner", "Third Owner",
            "Fourth & Above Owner", "Test Drive Car",
        ],
        "seats": [5, 4, 6, 7, 8, 9, 10, 14],
    }
    try:
        model = artifact["model"]
        pipeline = getattr(model, "regressor_", model)
        preprocessor = pipeline.named_steps["preprocessor"]
        encoder = preprocessor.named_transformers_["cat"]
        categorical_columns = next(
            columns for name, _, columns in preprocessor.transformers_ if name == "cat"
        )
        result = {}
        for column, values in zip(categorical_columns, encoder.categories_):
            if column == "seats":
                result[column] = sorted(int(value) for value in values)
            else:
                result[column] = sorted(str(value) for value in values)
        return result
    except (AttributeError, KeyError, StopIteration, TypeError, ValueError):
        return fallback


def format_price(value):
    return f"{value:,.0f}".replace(",", " ") + " ₹"


def style_chart(chart):
    return chart.configure(
        background="transparent", font="Inter"
    ).configure_view(
        strokeOpacity=0
    ).configure_axis(
        labelColor=MUTED, titleColor=TEXT, gridColor=GRID, domainColor=GRID
    ).configure_legend(
        labelColor=TEXT, titleColor=MUTED, orient="bottom"
    )


def histogram_chart(df, column):
    chart = alt.Chart(df[[column]].dropna()).mark_bar(color=ORANGE).encode(
        x=alt.X(f"{column}:Q", bin=alt.Bin(maxbins=45), title=column),
        y=alt.Y("count():Q", title="Число объектов"),
        tooltip=[alt.Tooltip("count():Q", title="Объектов")],
    ).properties(height=310)
    return style_chart(chart)


def category_chart(df, column):
    counts = df[column].value_counts().head(20).rename_axis(column).reset_index(name="count")
    chart = alt.Chart(counts).mark_bar(color=CYAN).encode(
        x=alt.X("count:Q", title="Число объектов"),
        y=alt.Y(f"{column}:N", sort="-x", title=column),
        tooltip=[column, "count"],
    ).properties(height=max(300, len(counts) * 24))
    return style_chart(chart)


def correlation_chart(df):
    preferred = [
        "selling_price", "year", "km_driven", "mileage", "engine",
        "max_power", "torque", "max_torque_rpm", "seats",
    ]
    columns = [column for column in preferred if column in df.columns]
    corr = df[columns].corr().stack().reset_index()
    corr.columns = ["feature_x", "feature_y", "correlation"]
    base = alt.Chart(corr).encode(
        x=alt.X("feature_x:N", title=None),
        y=alt.Y("feature_y:N", title=None),
        tooltip=[
            "feature_x", "feature_y",
            alt.Tooltip("correlation:Q", format=".3f"),
        ],
    )
    heatmap = base.mark_rect().encode(
        color=alt.Color(
            "correlation:Q",
            scale=alt.Scale(domain=[-1, 0, 1], range=[ORANGE, NAVY, CYAN]),
            title="Пирсон",
        )
    )
    labels = base.mark_text(fontSize=11, color=TEXT).encode(
        text=alt.Text("correlation:Q", format=".2f")
    )
    return style_chart((heatmap + labels).properties(height=430))


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root {
        --navy: #11232f;
        --surface: #182b36;
        --orange: #ff5432;
        --cyan: #2cc9ff;
        --text: #ede9e8;
        --muted: #a8b6bd;
    }
    .stApp { background: var(--navy); color: var(--text); }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1380px; padding: 2rem 3rem 3rem; }
    html, body, [class*="css"], .stMarkdown, p, label {
        font-family: 'Inter', 'Segoe UI', sans-serif;
        font-size: 16px;
        line-height: 1.55;
    }
    h1, h2, h3, h4 {
        font-family: 'Space Grotesk', 'Segoe UI', sans-serif;
        letter-spacing: -0.025em;
        color: var(--text);
    }
    h1 { font-size: clamp(2.2rem, 5vw, 4.2rem); line-height: 1.02; margin-bottom: 0.7rem; }
    h2 { font-size: 1.65rem; margin-top: 0.5rem; }
    h3 { font-size: 1.2rem; }
    code, pre, [data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace; }
    .brand-line {
        color: var(--orange); font-family: 'IBM Plex Mono', monospace;
        font-size: 0.78rem; letter-spacing: 0.16em; text-transform: uppercase;
        margin-bottom: 1.1rem;
    }
    .lead { color: var(--muted); max-width: 760px; font-size: 1.02rem; }
    [data-testid="stMetric"] {
        background: var(--surface); border: 1px solid #334852;
        border-radius: 8px; padding: 18px 20px;
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--text); font-size: 1.65rem; }
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 24px; border-bottom: 1px solid #334852; margin: 1.2rem 0 1.5rem;
    }
    [data-testid="stTabs"] [role="tab"] {
        height: 48px; color: var(--muted) !important; background: transparent; padding: 0 2px;
    }
    [data-testid="stTabs"] [role="tab"] p { color: inherit !important; }
    [data-testid="stTabs"] [aria-selected="true"] { color: var(--orange) !important; }
    [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label,
    .stRadio label p, .stSelectbox label p, .stNumberInput label p,
    .stSlider label p, .stCheckbox label p {
        color: var(--muted) !important;
    }
    .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
        min-height: 44px; border-radius: 8px; border: 1px solid var(--orange);
        background: var(--orange); color: #1c1c1a; font-weight: 700;
        transition: transform 160ms ease-out, background 160ms ease-out;
    }
    .stButton > button:hover, .stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover {
        background: #ff7358; border-color: #ff7358; color: #1c1c1a;
        transform: translateY(-1px);
    }
    button:focus-visible, input:focus-visible, [role="combobox"]:focus-visible {
        outline: 3px solid var(--cyan) !important; outline-offset: 2px;
    }
    [data-baseweb="input"], [data-baseweb="select"] > div,
    [data-testid="stFileUploaderDropzone"] {
        background-color: var(--surface); border-color: #405762; border-radius: 8px;
    }
    [data-testid="stDataFrame"] { border: 1px solid #334852; border-radius: 8px; }
    [data-testid="stExpander"] { border-color: #334852; background: rgba(24, 43, 54, 0.45); }
    .prediction {
        margin: 1.5rem 0 0.5rem; padding: 24px 0;
        border-top: 1px solid #405762; border-bottom: 1px solid #405762;
    }
    .prediction-label {
        color: var(--muted); font-family: 'IBM Plex Mono', monospace;
        font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.12em;
    }
    .prediction-value {
        color: var(--cyan); font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(2.2rem, 6vw, 4rem); font-weight: 600; line-height: 1.15;
    }
    .small-note { color: var(--muted); font-size: 0.9rem; }
    a { color: var(--cyan); }
    @media (max-width: 700px) {
        .block-container { padding: 1rem 1rem 2rem; }
        [data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 12px; }
        [data-testid="stMetric"] { padding: 14px; }
    }
    @media (prefers-reduced-motion: reduce) {
        * { transition: none !important; scroll-behavior: auto !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    artifact = load_artifact(str(MODEL_PATH))
except (FileNotFoundError, pickle.UnpicklingError, EOFError) as error:
    st.error(f"Не удалось загрузить models/model_artifacts.pickle: {error}")
    st.stop()

metrics = load_table(str(DATA_DIR / "model_metrics.csv"))
business_metrics = load_table(str(DATA_DIR / "business_metrics.csv"))
asymmetric_metrics = load_table(str(DATA_DIR / "asymmetric_metrics.csv"))
FINAL_MODEL = "Ridge + FE + log target"


def metric_value(table, column, default=np.nan):
    if table.empty or column not in table.columns:
        return default
    rows = table.loc[table["model"] == FINAL_MODEL, column]
    return float(rows.iloc[0]) if not rows.empty else default


st.markdown('<div class="brand-line">Car Price / ML Lab</div>', unsafe_allow_html=True)
st.title("Прогнозирование стоимости автомобиля")
summary_columns = st.columns(3)
summary_columns[0].metric("R2 на test", f"{metric_value(metrics, 'R2_test'):.4f}")
summary_columns[1].metric(
    "Прогнозов с ошибкой до 10%",
    f"{metric_value(business_metrics, 'business_test'):.1%}",
)
summary_columns[2].metric(
    "Асимметричная ошибка",
    f"{metric_value(asymmetric_metrics, 'asymmetric_test'):.4f}",
)

prediction_tab, eda_tab, model_tab, reports_tab = st.tabs(
    ["Прогноз", "EDA", "Модель и коэффициенты", "HTML отчеты"]
)

with prediction_tab:
    st.header("Новый прогноз")
    input_mode = st.radio(
        "Способ ввода", ["Один автомобиль", "CSV-файл"],
        horizontal=True, label_visibility="collapsed",
    )
    options = category_options(artifact)

    if input_mode == "Один автомобиль":
        with st.form("manual_prediction"):
            row = st.columns(3)
            brand_values = options.get("name", ["maruti"])
            brand_index = brand_values.index("maruti") if "maruti" in brand_values else 0
            brand = row[0].selectbox("Бренд", brand_values, index=brand_index)
            year = row[1].number_input(
                "Год выпуска", min_value=1900,
                max_value=2100, value=2017, step=1,
            )
            km_driven = row[2].number_input(
                "Пробег, км", min_value=0, value=70000, step=1000,
            )

            row = st.columns(4)
            fuel = row[0].selectbox(
                "Топливо", options["fuel"],
                index=options["fuel"].index("Petrol") if "Petrol" in options["fuel"] else 0,
            )
            seller_type = row[1].selectbox(
                "Продавец", options["seller_type"],
                index=options["seller_type"].index("Individual") if "Individual" in options["seller_type"] else 0,
            )
            transmission = row[2].selectbox(
                "Коробка передач", options["transmission"],
                index=options["transmission"].index("Manual") if "Manual" in options["transmission"] else 0,
            )
            owner = row[3].selectbox("Владелец", options["owner"])

            row = st.columns(4)
            seats = row[0].selectbox(
                "Число мест", options["seats"],
                index=options["seats"].index(5) if 5 in options["seats"] else 0,
            )
            mileage_value = row[1].number_input(
                "Расход", min_value=0.01, value=22.0, step=0.1,
            )
            mileage_unit = row[2].selectbox("Единица расхода", ["kmpl", "km/kg"])
            engine_value = row[3].number_input(
                "Объем двигателя, CC", min_value=1, value=1248, step=1,
            )

            row = st.columns(4)
            power_value = row[0].number_input(
                "Мощность, bhp", min_value=0.01, value=88.5, step=0.5,
            )
            torque_value = row[1].number_input(
                "Крутящий момент", min_value=0.01, value=190.0, step=1.0,
            )
            torque_unit = row[2].selectbox("Единица момента", ["Nm", "kgm"])
            rpm_value = row[3].number_input(
                "Максимум оборотов момента, RPM", min_value=1, value=4000, step=100,
            )
            submitted = st.form_submit_button(
                "Рассчитать стоимость", width="stretch"
            )

        manual_record = {
            "name": brand,
            "year": int(year),
            "km_driven": float(km_driven),
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner,
            "mileage": f"{mileage_value} {mileage_unit}",
            "engine": f"{engine_value} CC",
            "max_power": f"{power_value} bhp",
            "torque": f"{torque_value} {torque_unit} @ {rpm_value} rpm",
            "seats": float(seats),
        }
        if submitted:
            try:
                manual_price = predict_prices(pd.DataFrame([manual_record]), artifact)[0]
                st.session_state["manual_price"] = manual_price
                st.session_state["manual_record"] = manual_record
            except (ValueError, TypeError, KeyError) as error:
                st.error(f"Не удалось получить прогноз: {error}")
                st.session_state.pop("manual_price", None)

        if "manual_price" in st.session_state:
            st.markdown(
                '<div class="prediction"><div class="prediction-label">'
                'Оценка модели</div><div class="prediction-value">'
                + format_price(st.session_state["manual_price"])
                + '</div><div class="small-note">Это статистическая оценка, '
                'а не гарантированная рыночная цена.</div></div>',
                unsafe_allow_html=True,
            )

    else:
        st.write(
            "Загрузите CSV в исходном формате. Столбец selling_price необязателен; "
            "если он есть, приложение дополнительно сравнит прогноз с фактом."
        )
        template = pd.DataFrame([{
            "name": "Maruti Swift Dzire VDI", "year": 2014, "km_driven": 145500,
            "fuel": "Diesel", "seller_type": "Individual", "transmission": "Manual",
            "owner": "First Owner", "mileage": "23.4 kmpl", "engine": "1248 CC",
            "max_power": "74 bhp", "torque": "190Nm@ 2000rpm", "seats": 5,
        }])
        st.download_button(
            "Скачать шаблон CSV",
            data=template.to_csv(index=False).encode("utf-8-sig"),
            file_name="car_price_template.csv", mime="text/csv",
        )
        with st.expander("Обязательная схема данных"):
            st.code(", ".join(artifact.get("raw_feature_columns", DEFAULT_RAW_COLUMNS)))

        uploaded_file = st.file_uploader(
            "CSV с объектами", type=["csv"], key="prediction_csv"
        )
        if uploaded_file is not None:
            try:
                raw_input = read_uploaded_csv(uploaded_file)
                predictions = predict_prices(raw_input, artifact)
                result = raw_input.copy()
                result["predicted_price"] = predictions

                future_mask = pd.to_numeric(raw_input["year"], errors="coerce") > artifact["reference_year"]
                if future_mask.any():
                    st.warning(
                        f"В файле {int(future_mask.sum())} объектов новее года обучающей выборки. "
                        "Для них прогноз является экстраполяцией."
                    )

                summary = st.columns(3)
                summary[0].metric("Объектов", len(result))
                summary[1].metric("Медиана прогноза", format_price(np.median(predictions)))
                summary[2].metric("Средний прогноз", format_price(np.mean(predictions)))

                if "selling_price" in raw_input.columns:
                    actual = pd.to_numeric(raw_input["selling_price"], errors="coerce")
                    valid = actual.notna() & (actual > 0) & np.isfinite(predictions)
                    if valid.any():
                        y_true = actual[valid].to_numpy(dtype=float)
                        y_pred = predictions[valid.to_numpy()]
                        mse = np.mean((y_true - y_pred) ** 2)
                        r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum(
                            (y_true - y_true.mean()) ** 2
                        )
                        within_10 = np.mean(np.abs(y_pred - y_true) / y_true <= 0.1)
                        quality = st.columns(3)
                        quality[0].metric("R2 загруженных объектов", f"{r2:.4f}")
                        quality[1].metric("MSE", f"{mse:.3e}")
                        quality[2].metric("Ошибка до 10%", f"{within_10:.1%}")

                st.dataframe(
                    result, width="stretch", hide_index=True,
                    column_config={
                        "predicted_price": st.column_config.NumberColumn(
                            "Прогноз цены", format="%.0f ₹"
                        ),
                        "selling_price": st.column_config.NumberColumn(
                            "Фактическая цена", format="%.0f ₹"
                        ),
                    },
                )
                st.download_button(
                    "Скачать предсказания",
                    data=result.to_csv(index=False).encode("utf-8-sig"),
                    file_name="car_price_predictions.csv", mime="text/csv",
                )
            except (ValueError, TypeError, KeyError, pd.errors.ParserError) as error:
                st.error(f"Не удалось обработать файл: {error}")
        else:
            st.info("После загрузки файла предсказания появятся автоматически.")

with eda_tab:
    st.header("Исследование данных")
    source = st.radio(
        "Источник данных", ["Train", "Test", "Свой CSV"], horizontal=True
    )
    try:
        if source == "Свой CSV":
            eda_file = st.file_uploader("CSV для EDA", type=["csv"], key="eda_csv")
            if eda_file is None:
                st.info("Файл не выбран. Ниже показан локальный Train для примера.")
                raw_eda = load_csv_path(str(DATA_DIR / "cars_train.csv"))
            else:
                raw_eda = read_uploaded_csv(eda_file)
        else:
            filename = "cars_train.csv" if source == "Train" else "cars_test.csv"
            raw_eda = load_csv_path(str(DATA_DIR / filename))

        raw_columns = artifact.get("raw_feature_columns", DEFAULT_RAW_COLUMNS)
        if source == "Train":
            raw_eda = raw_eda.drop_duplicates(subset=raw_columns).reset_index(drop=True)
        eda_data = preprocess_raw(raw_eda, artifact)
        if "selling_price" in raw_eda.columns:
            eda_data["selling_price"] = pd.to_numeric(
                raw_eda["selling_price"], errors="coerce"
            )

        overview = st.columns(4)
        overview[0].metric("Строк", len(eda_data))
        overview[1].metric("Брендов", eda_data["name"].nunique())
        overview[2].metric("Пропусков после обработки", int(eda_data.isna().sum().sum()))
        if "selling_price" in eda_data:
            overview[3].metric(
                "Медиана цены", format_price(eda_data["selling_price"].median())
            )

        numeric_columns = eda_data.select_dtypes(include=np.number).columns.tolist()
        categorical_columns = ["name", "fuel", "seller_type", "transmission", "owner", "seats"]
        categorical_columns = [c for c in categorical_columns if c in eda_data]

        left, right = st.columns(2)
        with left:
            st.subheader("Распределение числового признака")
            default_hist = numeric_columns.index("selling_price") if "selling_price" in numeric_columns else 0
            hist_column = st.selectbox("Числовой признак", numeric_columns, index=default_hist)
            st.altair_chart(histogram_chart(eda_data, hist_column), width="stretch")
        with right:
            st.subheader("Частоты категорий")
            default_cat = categorical_columns.index("fuel") if "fuel" in categorical_columns else 0
            cat_column = st.selectbox("Категориальный признак", categorical_columns, index=default_cat)
            st.altair_chart(category_chart(eda_data, cat_column), width="stretch")

        st.subheader("Связь двух числовых признаков")
        axis_columns = st.columns(2)
        x_default = numeric_columns.index("max_power") if "max_power" in numeric_columns else 0
        y_default = numeric_columns.index("selling_price") if "selling_price" in numeric_columns else min(1, len(numeric_columns) - 1)
        x_column = axis_columns[0].selectbox("Ось X", numeric_columns, index=x_default)
        y_column = axis_columns[1].selectbox("Ось Y", numeric_columns, index=y_default)
        scatter_data = eda_data.sample(min(2500, len(eda_data)), random_state=42)
        tooltip = [c for c in ["name", "year", x_column, y_column] if c in scatter_data]
        scatter = alt.Chart(scatter_data).mark_circle(
            size=45, opacity=0.55, color=CYAN
        ).encode(
            x=alt.X(f"{x_column}:Q", title=x_column, scale=alt.Scale(zero=False)),
            y=alt.Y(f"{y_column}:Q", title=y_column, scale=alt.Scale(zero=False)),
            color=alt.Color("transmission:N") if "transmission" in scatter_data else alt.value(CYAN),
            tooltip=tooltip,
        ).properties(height=430).interactive()
        st.altair_chart(style_chart(scatter), width="stretch")

        st.subheader("Корреляция Пирсона")
        st.altair_chart(correlation_chart(eda_data), width="stretch")
        with st.expander("Показать обработанные данные"):
            st.dataframe(eda_data.head(200), width="stretch", hide_index=True)
    except (ValueError, TypeError, KeyError, FileNotFoundError) as error:
        st.error(f"Не удалось построить EDA: {error}")


with model_tab:
    st.header("Модель прогнозирования")
    st.write(
    "Для прогнозирования стоимости автомобиля используется линейная регрессия "
    "с гребневой регуляризацией. Для повышения качества прогнозов категориальные "
    "признаки преобразуются в бинарные столбцы, числовые признаки стандартизируются, "
    "а на основе исходных данных рассчитываются дополнительные характеристики автомобиля. "
    "При обучении цена представляется в логарифмической шкале, после чего результат "
    "автоматически переводится обратно в исходную денежную шкалу."
    )
    coefficients = load_table(str(DATA_DIR / "model_coefficients.csv"))
    if coefficients.empty:
        coefficient_names = artifact.get("coefficient_feature_names", [])
        coefficient_values = artifact.get("coefficients", [])
        coefficients = pd.DataFrame({
            "feature": coefficient_names, "coefficient": coefficient_values,
        })
    if not coefficients.empty:
        coefficients["abs_coefficient"] = coefficients["coefficient"].abs()
        controls = st.columns([1, 2])
        top_n = controls[0].slider(
            "Число коэффициентов", min_value=10,
            max_value=min(60, len(coefficients)), value=25, step=5,
        )
        sign = controls[1].radio(
            "Направление вклада", ["Все", "Положительный", "Отрицательный"],
            horizontal=True,
        )
        filtered = coefficients.copy()
        if sign == "Положительный":
            filtered = filtered.loc[filtered["coefficient"] > 0]
        elif sign == "Отрицательный":
            filtered = filtered.loc[filtered["coefficient"] < 0]
        top = filtered.nlargest(top_n, "abs_coefficient").sort_values("coefficient")

        coefficient_chart = alt.Chart(top).mark_bar().encode(
            x=alt.X(
                "coefficient:Q", title="Коэффициент для log1p(цены)",
                scale=alt.Scale(zero=True),
            ),
            y=alt.Y("feature:N", sort=top["feature"].tolist(), title=None),
            color=alt.condition(
                alt.datum.coefficient >= 0, alt.value(CYAN), alt.value(ORANGE)
            ),
            tooltip=[
                "feature", alt.Tooltip("coefficient:Q", format=".6f"),
                alt.Tooltip("abs_coefficient:Q", format=".6f"),
            ],
        ).properties(height=max(420, len(top) * 25))
        st.altair_chart(style_chart(coefficient_chart), width="stretch")
        st.caption(
            "Числовые признаки стандартизированы, категориальные закодированы через OHE. "
            "Коэффициенты показывают ассоциацию при прочих равных, но не причинность."
        )
        st.dataframe(
            top.sort_values("abs_coefficient", ascending=False),
            width="stretch", hide_index=True,
            column_config={
                "coefficient": st.column_config.NumberColumn("Коэффициент", format="%.6f"),
                "abs_coefficient": st.column_config.NumberColumn("Модуль", format="%.6f"),
            },
        )
    else:
        st.warning("Таблица коэффициентов не найдена.")

    with st.expander("Метрики всех экспериментов", expanded=True):
        if not metrics.empty:
            st.subheader("R2 и MSE")
            st.dataframe(
                metrics, width="stretch", hide_index=True,
                column_config={
                    "R2_train": st.column_config.NumberColumn(format="%.4f"),
                    "R2_test": st.column_config.NumberColumn(format="%.4f"),
                    "MSE_train": st.column_config.NumberColumn(format="%.3e"),
                    "MSE_test": st.column_config.NumberColumn(format="%.3e"),
                },
            )
        metric_left, metric_right = st.columns(2)
        with metric_left:
            if not business_metrics.empty:
                st.subheader("Доля ошибок до 10%")
                st.dataframe(business_metrics, width="stretch", hide_index=True)
        with metric_right:
            if not asymmetric_metrics.empty:
                st.subheader("Асимметричная метрика")
                st.dataframe(asymmetric_metrics, width="stretch", hide_index=True)

with reports_tab:
    st.header("Полные EDA отчеты")
    st.write(
        "Отчеты сохранены в репозитории и работают автономно. Их можно скачать "
        "или открыть внутри приложения."
    )
    report_name = st.radio(
        "Отчет", ["EDA train", "Сравнение train и test"], horizontal=True
    )
    report_path = EDA_DIR / (
        "report.html" if report_name == "EDA train" else "report_compare.html"
    )
    if report_path.exists():
        report_bytes = report_path.read_bytes()
        st.download_button(
            "Скачать HTML отчет", data=report_bytes,
            file_name=report_path.name, mime="text/html",
        )
        show_report = st.checkbox("Показать отчет внутри приложения")
        if show_report:
            components.html(
                report_bytes.decode("utf-8"), height=800, scrolling=True
            )
    else:
        st.warning(f"Файл {report_path.name} не найден.")

st.markdown("---")
st.caption(
    "Локальный запуск из корня репозитория: "
    "pip install -r streamlit_app/requirements.txt && "
    "streamlit run streamlit_app/app.py"
)
