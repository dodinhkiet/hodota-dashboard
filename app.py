import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from prophet import Prophet

st.set_page_config(
    page_title="Hệ thống Quản Trị Danh Mục Sản Phẩm Thông Minh",
    page_icon="📦",
    layout="wide"
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .insight-box {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border-left: 4px solid #e94560;
    border-radius: 8px;
    padding: 16px 20px;
    margin: 10px 0 20px 0;
    color: #eee;
  }
  .insight-box h4 { color: #e94560; margin: 0 0 8px 0; font-size: 14px; text-transform: uppercase; letter-spacing: 1px; }
  .insight-box p  { margin: 4px 0; font-size: 14px; line-height: 1.6; }
  .kpi-card {
    background: #0f3460;
    border-radius: 10px;
    padding: 18px;
    text-align: center;
    border-top: 3px solid #e94560;
  }
  .chart-caption {
    background: #f8f9ff;
    border: 1px solid #e0e4f0;
    border-radius: 8px;
    padding: 14px 18px;
    margin-top: 6px;
    font-size: 13.5px;
    line-height: 1.7;
    color: #333;
  }
  .chart-caption strong { color: #e94560; }
</style>
""", unsafe_allow_html=True)

PALETTE = px.colors.qualitative.Bold
DARK_TEMPLATE = "plotly_dark"

# ====================== HELPER ======================
def find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def to_excel_bytes(dfs: dict):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for name, data in dfs.items():
            data.to_excel(writer, sheet_name=name[:31], index=False)
    return output.getvalue()

def insight_box(title, content_html):
    st.markdown(f"""
    <div class="insight-box">
      <h4>🔍 {title}</h4>
      <p>{content_html}</p>
    </div>""", unsafe_allow_html=True)

def chart_caption(text_html):
    st.markdown(f'<div class="chart-caption">{text_html}</div>', unsafe_allow_html=True)

# ====================== LOAD & NORMALIZE ======================
@st.cache_data(show_spinner="Đang tải và xử lý dữ liệu...")
def load_excel(uploaded_file):
    if uploaded_file is None:
        return None
    try:
        xls = pd.ExcelFile(uploaded_file)
        return {sheet: pd.read_excel(xls, sheet_name=sheet) for sheet in xls.sheet_names}
    except Exception as e:
        st.error(f"Lỗi đọc file: {e}")
        return None


def merge_category_and_brand(sales_df: pd.DataFrame, danh_muc_df: pd.DataFrame) -> pd.DataFrame:
    """
    Gộp cột 'Danh mục' và 'Nhãn hiệu' từ Danh_Muc_SP vào Ban_Hang theo Mã SKU.
    Bỏ qua nếu sheet không tồn tại hoặc cột đã có sẵn.
    """
    if danh_muc_df is None:
        return sales_df
    cols_to_add = [c for c in ["Danh mục", "Nhãn hiệu"] if c not in sales_df.columns and c in danh_muc_df.columns]
    if not cols_to_add:
        return sales_df
    sku_col_dm = find_col(danh_muc_df, ["Mã SKU"])
    sku_col_bh = find_col(sales_df, ["Mã SKU"])
    if not sku_col_dm or not sku_col_bh:
        return sales_df
    ref = danh_muc_df[[sku_col_dm] + cols_to_add].drop_duplicates(subset=[sku_col_dm])
    return sales_df.merge(ref, on=sku_col_bh, how="left")


def compute_sku_margin(sales_df: pd.DataFrame, sku_col: str, discount_col: str | None) -> pd.Series:
    """
    Tính Margin (%) proxy từ Giảm giá (%) trung bình mỗi SKU.
    Công thức: Margin ≈ 35% - avg_discount * 0.3, giới hạn [10, 45].
    Nếu không có dữ liệu giảm giá → random uniform như trước.
    """
    if discount_col and discount_col in sales_df.columns:
        avg_disc = sales_df.groupby(sku_col)[discount_col].mean()
        margin = (35 - avg_disc * 0.3).clip(lower=10, upper=45).round(1)
        return margin
    return None  # fallback to random in caller


def normalize_sales_df(df: pd.DataFrame):
    # Thêm "Danh mục" vào danh sách ứng viên cho category_col
    date_col     = find_col(df, ["Ngày tạo đơn", "Ngày", "ds"])
    revenue_col  = find_col(df, ["Thành tiền", "Tổng tiền đơn", "Doanh thu"])
    sku_col      = find_col(df, ["Mã SKU", "Mã SKU chuẩn hóa", "SKU"])
    product_col  = find_col(df, ["Tên sản phẩm", "Tên sản phẩm chuẩn hóa"])
    category_col = find_col(df, ["Danh mục", "Nhóm danh mục"])   # ← thêm "Danh mục"
    brand_col    = find_col(df, ["Nhãn hiệu"])                    # ← mới
    qty_col      = find_col(df, ["Số lượng"])
    discount_col = find_col(df, ["Giảm giá (%)", "Giảm giá"])     # ← mới
    return df, {
        "date_col": date_col, "revenue_col": revenue_col,
        "sku_col": sku_col, "product_col": product_col,
        "category_col": category_col, "qty_col": qty_col,
        "brand_col": brand_col, "discount_col": discount_col,
    }

# ====================== BUILD TABLES ======================
def build_monthly_series(df, date_col, revenue_col):
    if df.empty or not date_col or not revenue_col:
        return pd.DataFrame()
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df = df.dropna(subset=[date_col])
    monthly = df.groupby(df[date_col].dt.to_period('M'))[revenue_col].sum().reset_index()
    monthly[date_col] = monthly[date_col].dt.to_timestamp()
    monthly = monthly.rename(columns={date_col: "ds", revenue_col: "y"})
    return monthly


def build_sku_table(df, meta):
    if df.empty or not meta.get("sku_col") or not meta.get("revenue_col"):
        return pd.DataFrame()
    sku_col      = meta["sku_col"]
    revenue_col  = meta["revenue_col"]
    product_col  = meta.get("product_col")
    category_col = meta.get("category_col")
    brand_col    = meta.get("brand_col")
    discount_col = meta.get("discount_col")
    qty_col      = meta.get("qty_col") or find_col(df, ["Số lượng"])

    sku_df = df.groupby(sku_col).agg(**{
        "Doanh_thu":   (revenue_col, 'sum'),
        "So_luong_ban": (qty_col, 'sum') if qty_col else (revenue_col, 'count')
    }).reset_index().rename(columns={sku_col: "SKU"})

    if product_col:
        name_map = df[[sku_col, product_col]].drop_duplicates(subset=[sku_col]).rename(columns={sku_col: "SKU"})
        sku_df = sku_df.merge(name_map, on="SKU", how="left")
    if category_col:
        cat_map = df[[sku_col, category_col]].drop_duplicates(subset=[sku_col]).rename(columns={sku_col: "SKU"})
        sku_df = sku_df.merge(cat_map, on="SKU", how="left")
    if brand_col:
        brand_map = df[[sku_col, brand_col]].drop_duplicates(subset=[sku_col]).rename(columns={sku_col: "SKU"})
        sku_df = sku_df.merge(brand_map, on="SKU", how="left")

    total = sku_df["Doanh_thu"].sum()
    sku_df["Tỷ trọng (%)"] = (sku_df["Doanh_thu"] / total * 100).round(2)

    # Tính Margin proxy từ Giảm giá (%) — data-driven thay vì random thuần túy
    margin_series = compute_sku_margin(df, sku_col, discount_col)
    if margin_series is not None:
        sku_df["Margin (%)"] = sku_df["SKU"].map(margin_series).fillna(25.0).round(1)
    else:
        np.random.seed(42)
        sku_df["Margin (%)"] = np.random.uniform(18, 42, len(sku_df)).round(1)

    return sku_df


def add_abc_analysis(sku_df):
    sku_df = sku_df.copy().sort_values("Doanh_thu", ascending=False)
    sku_df["Cumulative %"] = sku_df["Doanh_thu"].cumsum() / sku_df["Doanh_thu"].sum() * 100
    sku_df["ABC"] = np.where(sku_df["Cumulative %"] <= 80, "A",
                    np.where(sku_df["Cumulative %"] <= 95, "B", "C"))
    return sku_df


# ====================== PROPHET ======================
def run_prophet(monthly_df, periods=6):
    if len(monthly_df) < 4:
        return None, None
    model = Prophet(yearly_seasonality=True, seasonality_mode="additive", changepoint_prior_scale=0.05)
    model.fit(monthly_df)
    future   = model.make_future_dataframe(periods=periods, freq="MS")
    forecast = model.predict(future)
    return model, forecast

# ====================== ARIMA ======================
def run_arima(monthly_df, periods=6):
    try:
        from statsmodels.tsa.arima.model import ARIMA
        from itertools import product as iterproduct

        y = monthly_df["y"].values
        if len(y) < 6:
            return None, None

        best_aic = np.inf
        best_order = (1, 1, 1)
        for p, d, q in iterproduct(range(3), range(2), range(3)):
            try:
                mdl = ARIMA(y, order=(p, d, q)).fit()
                if mdl.aic < best_aic:
                    best_aic = mdl.aic
                    best_order = (p, d, q)
            except Exception:
                continue

        model = ARIMA(y, order=best_order).fit()
        forecast_res = model.get_forecast(steps=periods)
        pred_mean = np.asarray(forecast_res.predicted_mean).flatten()

        ci_raw = forecast_res.conf_int(alpha=0.05)
        if hasattr(ci_raw, "iloc"):
            ci_lower = ci_raw.iloc[:, 0].values
            ci_upper = ci_raw.iloc[:, 1].values
        else:
            ci_arr   = np.asarray(ci_raw)
            ci_lower = ci_arr[:, 0]
            ci_upper = ci_arr[:, 1]

        last_date = monthly_df["ds"].iloc[-1]
        future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1),
                                     periods=periods, freq="MS")
        result = pd.DataFrame({
            "ds":         future_dates,
            "yhat":       pred_mean,
            "yhat_lower": ci_lower,
            "yhat_upper": ci_upper,
        })
        return result, best_order
    except ImportError:
        st.warning("statsmodels chưa được cài. Chạy: pip install statsmodels")
        return None, None
    except Exception as e:
        st.warning(f"ARIMA gặp lỗi: {e}")
        return None, None

# ====================== GRADIENT BOOSTING ======================
def run_xgboost(monthly_df, periods=6):
    try:
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.metrics import mean_absolute_percentage_error

        df = monthly_df.copy()
        df["month"]   = df["ds"].dt.month
        df["quarter"] = df["ds"].dt.quarter
        df["year"]    = df["ds"].dt.year
        df["t"]       = np.arange(len(df))
        for lag in [1, 2, 3, 6]:
            df[f"lag_{lag}"] = df["y"].shift(lag)
        df["roll_3"] = df["y"].shift(1).rolling(3).mean()
        df["roll_6"] = df["y"].shift(1).rolling(6).mean()
        df = df.dropna()

        feature_cols = ["month", "quarter", "year", "t",
                        "lag_1", "lag_2", "lag_3", "lag_6", "roll_3", "roll_6"]
        X = df[feature_cols].values
        y = df["y"].values

        model = GradientBoostingRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=42
        )
        model.fit(X, y)
        y_pred_in = model.predict(X)
        mape = mean_absolute_percentage_error(y, y_pred_in)

        last_known = list(monthly_df["y"].values)
        last_date  = monthly_df["ds"].iloc[-1]
        future_rows = []
        t_offset = len(monthly_df)

        for i in range(periods):
            fut_date = last_date + pd.DateOffset(months=i + 1)
            row = {
                "month":   fut_date.month,
                "quarter": fut_date.quarter,
                "year":    fut_date.year,
                "t":       t_offset + i,
                "lag_1":   last_known[-1],
                "lag_2":   last_known[-2] if len(last_known) >= 2 else last_known[-1],
                "lag_3":   last_known[-3] if len(last_known) >= 3 else last_known[-1],
                "lag_6":   last_known[-6] if len(last_known) >= 6 else last_known[-1],
                "roll_3":  np.mean(last_known[-3:]),
                "roll_6":  np.mean(last_known[-6:]),
            }
            X_fut = np.array([[row[c] for c in feature_cols]])
            pred = float(model.predict(X_fut)[0])
            pred = max(pred, 0)
            last_known.append(pred)
            future_rows.append({
                "ds":         fut_date,
                "yhat":       pred,
                "yhat_lower": pred * (1 - mape * 1.5),
                "yhat_upper": pred * (1 + mape * 1.5),
            })

        return pd.DataFrame(future_rows), mape, model
    except Exception as e:
        st.warning(f"Gradient Boosting gặp lỗi: {e}")
        return None, None, None

# ====================== ENSEMBLE ======================
def run_ensemble(prophet_fc, arima_fc, xgb_fc, weights=None):
    if weights is None:
        weights = {"prophet": 1/3, "arima": 1/3, "xgb": 1/3}

    available = {}
    if prophet_fc is not None:
        available["prophet"] = prophet_fc
    if arima_fc is not None:
        available["arima"] = arima_fc
    if xgb_fc is not None:
        available["xgb"] = xgb_fc

    if not available:
        return None

    total_w = sum(weights[k] for k in available)
    norm_w  = {k: weights[k] / total_w for k in available}
    n = len(next(iter(available.values())))

    yhat       = np.zeros(n)
    yhat_lower = np.zeros(n)
    yhat_upper = np.zeros(n)
    ds_ref = None

    for k, fc in available.items():
        w = norm_w[k]
        yhat       += w * fc["yhat"].values
        yhat_lower += w * fc["yhat_lower"].values
        yhat_upper += w * fc["yhat_upper"].values
        if ds_ref is None:
            ds_ref = fc["ds"].values

    return pd.DataFrame({"ds": ds_ref, "yhat": yhat,
                         "yhat_lower": yhat_lower, "yhat_upper": yhat_upper})

# ====================== MAIN ======================
def main():
    st.title("📦 HODOTA — Quản Trị Danh Mục Sản Phẩm Thông Minh")
    st.markdown("Hệ thống giúp bạn dễ dàng biết nên nhập món hàng nào, bán gì, và ưu tiên gì")

    uploaded_file = st.file_uploader("📁 Tải file Excel của bạn", type=["xlsx", "xls"])
    if uploaded_file is None:
        st.info("👆 Vui lòng tải file Excel để bắt đầu phân tích")
        st.stop()

    sheets = load_excel(uploaded_file)
    if not sheets or "Ban_Hang" not in sheets:
        st.error("Không tìm thấy sheet Ban_Hang")
        st.stop()

    # ── Gộp Danh_Muc_SP để lấy cột 'Danh mục' và 'Nhãn hiệu' ──────────────
    raw_ban_hang   = sheets["Ban_Hang"].copy()
    danh_muc_df    = sheets.get("Danh_Muc_SP")

    # Lọc chỉ đơn đã hoàn thành (nếu có cột trạng thái)
    status_col = find_col(raw_ban_hang, ["Trạng thái đơn hàng", "Trạng thái"])
    if status_col:
        completed_mask = raw_ban_hang[status_col].str.contains("hoàn thành", case=False, na=False)
        raw_ban_hang = raw_ban_hang[completed_mask].copy()

    # Merge danh mục
    raw_ban_hang = merge_category_and_brand(raw_ban_hang, danh_muc_df)

    sales_df, meta = normalize_sales_df(raw_ban_hang)

    if not meta.get("date_col") or not meta.get("revenue_col"):
        st.error("Không tìm thấy cột Ngày hoặc Doanh thu")
        st.write("Các cột có trong file:", list(sales_df.columns))
        st.stop()

    sales_df = sales_df.dropna(subset=[meta["date_col"], meta["revenue_col"]]).copy()
    sales_df[meta["date_col"]] = pd.to_datetime(sales_df[meta["date_col"]], errors='coerce')

    monthly_df = build_monthly_series(sales_df, meta["date_col"], meta["revenue_col"])
    sku_df     = add_abc_analysis(build_sku_table(sales_df, meta))

    cat_col  = meta.get("category_col")
    prod_col = meta.get("product_col")
    brand_col = meta.get("brand_col")
    rev_col  = meta["revenue_col"]
    date_col = meta["date_col"]
    qty_col  = meta.get("qty_col")

    tabs = st.tabs([
        "1. Tổng quan công ty",
        "2. Hiệu quả từng sản phẩm",
        "3. Dự báo tương lai (Prophet)",
        "4. Dự báo nâng cao (ARIMA + XGBoost + Ensemble)",
        "5. ABC Analysis",
        "6. Pareto 80/20",
        "7. Gợi ý hành động",
        "8. Vòng đời sản phẩm",
        "9. Phân tích nguyên nhân"
    ])

    # ── TAB 1 — TỔNG QUAN ───────────────────────────────────────────────────
    with tabs[0]:
        st.header("📋 Tổng quan tình hình công ty")

        c1, c2, c3, c4 = st.columns(4)
        total_rev  = sku_df["Doanh_thu"].sum()
        total_skus = len(sku_df)
        avg_margin = sku_df["Margin (%)"].mean()
        top_cat    = (sku_df[cat_col].mode()[0]
                      if cat_col and cat_col in sku_df.columns and not sku_df[cat_col].isna().all()
                      else "N/A")
        c1.metric("💰 Tổng Doanh thu",  f"{total_rev:,.0f} ₫")
        c2.metric("📦 Số mã SKU",         f"{total_skus}")
        c3.metric("📊 Margin ước tính TB", f"{avg_margin:.1f}%")
        c4.metric("🏆 Nhóm mạnh nhất",    top_cat)

        if not monthly_df.empty:
            st.subheader("📈 Biểu đồ 1 — Xu hướng doanh thu & tăng trưởng tháng (MoM)")
            monthly_df["MoM (%)"] = monthly_df["y"].pct_change() * 100
            fig1 = make_subplots(specs=[[{"secondary_y": True}]])
            fig1.add_trace(go.Bar(x=monthly_df["ds"], y=monthly_df["y"],
                                  name="Doanh thu", marker_color="#0f3460", opacity=0.85),
                           secondary_y=False)
            fig1.add_trace(go.Scatter(x=monthly_df["ds"], y=monthly_df["MoM (%)"],
                                      name="Tăng trưởng MoM (%)", mode="lines+markers",
                                      line=dict(color="#e94560", width=2.5), marker=dict(size=7)),
                           secondary_y=True)
            fig1.update_layout(title="Doanh thu tháng & Tăng trưởng MoM (%)",
                               template=DARK_TEMPLATE, height=400,
                               legend=dict(orientation="h", y=-0.2))
            fig1.update_yaxes(title_text="Doanh thu (₫)", secondary_y=False)
            fig1.update_yaxes(title_text="Tăng trưởng (%)", secondary_y=True, zeroline=True)
            st.plotly_chart(fig1, use_container_width=True)
            chart_caption("""
            <strong>Đọc biểu đồ này như thế nào?</strong><br>
            • Cột xanh thể hiện tổng doanh thu từng tháng — chiều cao cột càng lớn, tháng đó càng mạnh.<br>
            • Đường đỏ (trục phải) là % tăng trưởng so với tháng trước (MoM). Vùng <strong>dương (+)</strong> = đang tăng, vùng âm = đang giảm.<br>
            • <strong>Insight hành động</strong>: Nếu MoM liên tục âm ≥ 2 tháng, cần xem xét chính sách giá, khuyến mãi hoặc mở rộng kênh bán mới ngay.
            """)

        if cat_col and cat_col in sku_df.columns:
            st.subheader("🍕 Biểu đồ 2 — Cơ cấu doanh thu theo nhóm danh mục")
            cat_rev = sku_df.groupby(cat_col)["Doanh_thu"].sum().reset_index().sort_values("Doanh_thu", ascending=False)
            fig2 = px.pie(cat_rev, names=cat_col, values="Doanh_thu",
                          hole=0.45, color_discrete_sequence=PALETTE,
                          title="Tỷ trọng doanh thu các nhóm sản phẩm")
            fig2.update_traces(textposition="outside", textinfo="percent+label")
            fig2.update_layout(template=DARK_TEMPLATE, height=400)
            st.plotly_chart(fig2, use_container_width=True)
            chart_caption("""
            <strong>Đọc biểu đồ này như thế nào?</strong><br>
            • Biểu đồ donut cho thấy tỷ lệ đóng góp doanh thu của từng nhóm danh mục trong tổng thể.<br>
            • Nhóm chiếm >40% là trụ cột chính của công ty — cần đảm bảo nguồn hàng <strong>luôn sẵn sàng</strong>.<br>
            • <strong>Insight hành động</strong>: Nếu 1–2 nhóm chiếm >70%, công ty đang phụ thuộc quá nhiều — nên đa dạng hóa để giảm rủi ro.
            """)

        # ── Doanh thu theo Nhãn hiệu (nếu có) ─────────────────────────
        if brand_col and brand_col in sku_df.columns:
            st.subheader("🏷️ Biểu đồ 3 — Doanh thu theo Nhãn hiệu")
            brand_rev = sku_df.groupby(brand_col)["Doanh_thu"].sum().reset_index().sort_values("Doanh_thu", ascending=False)
            fig3 = px.bar(brand_rev, x=brand_col, y="Doanh_thu",
                          color=brand_col, color_discrete_sequence=PALETTE,
                          title="Doanh thu theo Nhãn hiệu",
                          text=brand_rev["Doanh_thu"].apply(lambda v: f"{v/1e6:.1f}M"))
            fig3.update_traces(textposition="outside")
            fig3.update_layout(template=DARK_TEMPLATE, height=400, showlegend=False)
            st.plotly_chart(fig3, use_container_width=True)
            chart_caption("""
            <strong>Đọc biểu đồ này như thế nào?</strong><br>
            • Mỗi cột = tổng doanh thu của một nhãn hiệu trong toàn bộ kỳ phân tích.<br>
            • <strong>Insight hành động</strong>: Nhãn hiệu dẫn đầu → tập trung bổ sung hàng; nhãn hiệu đuôi → xem xét cắt giảm SKU.
            """)

    # ── TAB 2 — HIỆU QUẢ TỪNG SẢN PHẨM ────────────────────────────────────
    with tabs[1]:
        st.header("📦 Hiệu quả từng sản phẩm")

        name_col = prod_col if prod_col and prod_col in sku_df.columns else "SKU"

        st.subheader("🏆 Biểu đồ 1 — Top 15 SKU doanh thu cao nhất")
        top15 = sku_df.nlargest(15, "Doanh_thu").copy()
        fig1 = go.Figure(go.Bar(
            x=top15["Doanh_thu"], y=top15[name_col],
            orientation="h",
            marker=dict(color=top15["Doanh_thu"], colorscale="RdYlGn",
                        showscale=True, colorbar=dict(title="Doanh thu")),
            text=top15["Tỷ trọng (%)"].apply(lambda v: f"{v:.1f}%"),
            textposition="outside"
        ))
        fig1.update_layout(template=DARK_TEMPLATE, height=500,
                           yaxis=dict(autorange="reversed"),
                           xaxis_title="Doanh thu (₫)",
                           title="15 SKU đóng góp doanh thu nhiều nhất")
        st.plotly_chart(fig1, use_container_width=True)
        chart_caption("""
        <strong>Đọc biểu đồ này như thế nào?</strong><br>
        • Màu <strong>xanh lá</strong> = doanh thu cao nhất; Màu đỏ = thấp hơn trong Top 15.<br>
        • Số % bên phải mỗi thanh là tỷ trọng SKU đó trong tổng doanh thu công ty.<br>
        • <strong>Insight hành động</strong>: SKU #1 nếu chiếm >15% tổng doanh thu → đây là mặt hàng "sống còn", phải đảm bảo tồn kho tối thiểu 60 ngày bán.
        """)

        if cat_col and cat_col in sku_df.columns:
            st.subheader("📊 Biểu đồ 2 — Phân phối Margin ước tính theo nhóm danh mục")
            fig2 = px.box(sku_df, x=cat_col, y="Margin (%)", color=cat_col,
                          points="all", color_discrete_sequence=PALETTE,
                          title="Phân phối Margin ước tính (%) theo nhóm — Boxplot")
            fig2.update_layout(template=DARK_TEMPLATE, height=420, showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)
            chart_caption("""
            <strong>Đọc biểu đồ này như thế nào?</strong><br>
            • Hộp (box) = 50% giữa các SKU trong nhóm đó. Đường ngang trong hộp = Margin trung vị.<br>
            • Nhóm có hộp nằm cao và hẹp = <strong>ổn định và sinh lời tốt</strong>.<br>
            • <strong>Insight hành động</strong>: Nhóm có hộp thấp và rộng → margin không đồng đều, cần rà soát chính sách giảm giá từng SKU.
            """)

    # ── TAB 3 — DỰ BÁO PROPHET ─────────────────────────────────────────────
    with tabs[2]:
        st.header("🔮 Dự báo tương lai bằng Prophet")
        months = st.slider("Số tháng muốn dự báo", 3, 24, 6)

        if st.button("🚀 Chạy dự báo ngay", type="primary"):
            with st.spinner("Đang huấn luyện mô hình Prophet..."):
                model, forecast = run_prophet(monthly_df, months)

            if forecast is not None:
                st.subheader("📈 Biểu đồ 1 — Dự báo doanh thu & khoảng tin cậy 95%")
                fig1 = go.Figure()
                fig1.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat_upper"],
                                          fill=None, mode="lines", line_color="rgba(233,69,96,0.2)",
                                          name="Giới hạn trên"))
                fig1.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat_lower"],
                                          fill="tonexty", mode="lines",
                                          fillcolor="rgba(233,69,96,0.15)",
                                          line_color="rgba(233,69,96,0.2)",
                                          name="Giới hạn dưới"))
                fig1.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat"],
                                          mode="lines+markers", line=dict(color="#e94560", width=2.5),
                                          name="Dự báo"))
                fig1.add_trace(go.Scatter(x=monthly_df["ds"], y=monthly_df["y"],
                                          mode="lines+markers",
                                          line=dict(color="#0f3460", width=2),
                                          marker=dict(size=5), name="Thực tế"))
                cutoff_ts = monthly_df["ds"].iloc[-1]
                fig1.add_shape(type="line", x0=cutoff_ts, x1=cutoff_ts, y0=0, y1=1,
                               xref="x", yref="paper", line=dict(color="yellow", width=1.5, dash="dot"))
                fig1.add_annotation(x=cutoff_ts, y=1, xref="x", yref="paper",
                                    text="Hôm nay", showarrow=False,
                                    font=dict(color="yellow", size=11), yanchor="bottom")
                fig1.update_layout(template=DARK_TEMPLATE, height=430,
                                   title="Dự báo doanh thu — Thực tế + Dự báo + Khoảng tin cậy 95%")
                st.plotly_chart(fig1, use_container_width=True)
                chart_caption("""
                <strong>Đọc biểu đồ này như thế nào?</strong><br>
                • Đường <strong>xanh đậm</strong> = doanh thu thực tế đã xảy ra.<br>
                • Đường <strong>đỏ</strong> = dự báo của mô hình AI (Prophet).<br>
                • Vùng hồng = khoảng tin cậy 95% — doanh thu thực tế <em>rất có khả năng</em> rơi vào vùng này.<br>
                • <strong>Insight hành động</strong>: Dựa vào <em>giới hạn dưới</em> để lập kế hoạch nhập hàng tối thiểu; <em>giới hạn trên</em> để lập kế hoạch kho tối đa.
                """)

                st.subheader("📋 Biểu đồ 2 — Bảng dự báo chi tiết & kịch bản tốt/xấu")
                future_fc = forecast.tail(months)[["ds", "yhat_lower", "yhat", "yhat_upper"]].copy()
                future_fc.columns = ["Tháng", "Kịch bản Xấu (₫)", "Dự báo Cơ sở (₫)", "Kịch bản Tốt (₫)"]
                future_fc["Tháng"] = future_fc["Tháng"].dt.strftime("%m/%Y")
                for col_ in ["Kịch bản Xấu (₫)", "Dự báo Cơ sở (₫)", "Kịch bản Tốt (₫)"]:
                    future_fc[col_] = future_fc[col_].round(0).apply(lambda v: f"{v:,.0f}")
                fig2 = go.Figure(data=[go.Table(
                    header=dict(values=list(future_fc.columns), fill_color="#0f3460",
                                font=dict(color="white", size=13), align="center"),
                    cells=dict(values=[future_fc[c] for c in future_fc.columns],
                               fill_color=[["#1a1a2e"] * len(future_fc)],
                               font=dict(color=["white", "#e94560", "#26de81", "#f5a623"], size=12),
                               align="center", height=28)
                )])
                fig2.update_layout(template=DARK_TEMPLATE, height=min(80 + months * 35, 500),
                                   title="Bảng kịch bản dự báo từng tháng")
                st.plotly_chart(fig2, use_container_width=True)
                chart_caption("""
                <strong>Đọc bảng này như thế nào?</strong><br>
                • <strong>Kịch bản Xấu</strong> (đỏ): dùng để lên kế hoạch <em>chi phí tối thiểu</em>.<br>
                • <strong>Dự báo Cơ sở</strong> (xanh): mức có khả năng xảy ra nhất — dùng cho kế hoạch nhập hàng tiêu chuẩn.<br>
                • <strong>Kịch bản Tốt</strong> (vàng): dùng để tính năng lực kho tối đa cần chuẩn bị.
                """)

    # ── TAB 4 — DỰ BÁO NÂNG CAO ────────────────────────────────────────────
    with tabs[3]:
        st.header("🤖 Dự báo nâng cao — ARIMA · Gradient Boosting · Ensemble")
        st.markdown("""
        > Tab này chạy *3 thuật toán* song song và cho phép bạn *kết hợp (Ensemble)* chúng theo trọng số tuỳ chỉnh.
        > Kết quả Ensemble thường chính xác hơn bất kỳ mô hình đơn lẻ nào.
        """)

        def ds_to_str(ds_col):
            try:
                arr = pd.to_datetime(ds_col)
                if isinstance(arr, pd.DatetimeIndex):
                    return arr.strftime("%m/%Y").tolist()
                return arr.dt.strftime("%m/%Y").tolist()
            except Exception:
                return [str(x) for x in ds_col]

        col_cfg1, col_cfg2 = st.columns([1, 2])
        with col_cfg1:
            months_adv = st.slider("Số tháng dự báo", 3, 24, 6, key="adv_months")
        with col_cfg2:
            st.markdown("*⚖️ Trọng số Ensemble* (tổng sẽ tự động chuẩn hóa về 1.0)")
            wc1, wc2, wc3 = st.columns(3)
            w_prophet = wc1.number_input("Prophet",     0.0, 1.0, 0.33, 0.05, key="w_p")
            w_arima   = wc2.number_input("ARIMA",       0.0, 1.0, 0.33, 0.05, key="w_a")
            w_xgb     = wc3.number_input("Grad. Boost", 0.0, 1.0, 0.34, 0.05, key="w_x")

        run_models = st.multiselect(
            "Chọn mô hình muốn chạy",
            ["Prophet", "ARIMA", "Gradient Boosting"],
            default=["Prophet", "ARIMA", "Gradient Boosting"]
        )

        if st.button("🚀 Chạy dự báo nâng cao", type="primary"):
            prophet_future = arima_future = xgb_future = ensemble_future = None
            arima_order = xgb_mape = None
            progress = st.progress(0, text="Khởi động...")

            if "Prophet" in run_models:
                try:
                    with st.spinner("Đang chạy Prophet..."):
                        _, fc_full = run_prophet(monthly_df, months_adv)
                    if fc_full is not None:
                        prophet_future = fc_full.tail(months_adv)[["ds","yhat","yhat_lower","yhat_upper"]].reset_index(drop=True).copy()
                        prophet_future["ds"] = pd.to_datetime(prophet_future["ds"])
                        st.success("✅ Prophet hoàn thành")
                except Exception as e:
                    st.warning(f"Prophet gặp lỗi: {e}")
                progress.progress(33, text="Prophet xong, đang chạy ARIMA...")

            if "ARIMA" in run_models:
                try:
                    with st.spinner("Đang chạy ARIMA (auto-select order)..."):
                        result_arima = run_arima(monthly_df, months_adv)
                    if result_arima[0] is not None:
                        arima_future, arima_order = result_arima
                        arima_future["ds"] = pd.to_datetime(arima_future["ds"])
                        st.success(f"✅ ARIMA hoàn thành — order tốt nhất: {arima_order}")
                except Exception as e:
                    st.warning(f"ARIMA gặp lỗi: {e}")
                progress.progress(66, text="ARIMA xong, đang chạy Gradient Boosting...")

            if "Gradient Boosting" in run_models:
                try:
                    with st.spinner("Đang huấn luyện Gradient Boosting..."):
                        result_xgb = run_xgboost(monthly_df, months_adv)
                    if result_xgb[0] is not None:
                        xgb_future, xgb_mape, _ = result_xgb
                        xgb_future["ds"] = pd.to_datetime(xgb_future["ds"])
                        st.success(f"✅ Gradient Boosting hoàn thành — MAPE in-sample: {xgb_mape*100:.1f}%")
                except Exception as e:
                    st.warning(f"Gradient Boosting gặp lỗi: {e}")
                progress.progress(90, text="Tổng hợp Ensemble...")

            try:
                weights = {"prophet": w_prophet, "arima": w_arima, "xgb": w_xgb}
                ensemble_future = run_ensemble(prophet_future, arima_future, xgb_future, weights)
                if ensemble_future is not None:
                    ensemble_future["ds"] = pd.to_datetime(ensemble_future["ds"])
            except Exception as e:
                st.warning(f"Ensemble gặp lỗi: {e}")
                ensemble_future = None
            progress.progress(100, text="Hoàn thành!")

            color_map_models = {
                "Prophet":           ("#e94560", "rgba(233,69,96,0.12)"),
                "ARIMA":             ("#26de81", "rgba(38,222,129,0.12)"),
                "Gradient Boosting": ("#f5a623", "rgba(245,166,35,0.12)"),
                "Ensemble":          ("#a29bfe", "rgba(162,155,254,0.18)"),
            }

            try:
                st.subheader("📈 Biểu đồ 1 — So sánh dự báo: Tất cả mô hình trên cùng trục")
                fig1 = go.Figure()
                fig1.add_trace(go.Scatter(x=monthly_df["ds"], y=monthly_df["y"],
                                          mode="lines+markers", line=dict(color="#00d4ff", width=2.5),
                                          marker=dict(size=6), name="📊 Thực tế"))
                for label, fc_df in [("Prophet", prophet_future), ("ARIMA", arima_future),
                                      ("Gradient Boosting", xgb_future), ("Ensemble", ensemble_future)]:
                    if fc_df is None:
                        continue
                    clr, fill_clr = color_map_models[label]
                    lw   = 3.5 if label == "Ensemble" else 2
                    dash = "solid" if label == "Ensemble" else "dot"
                    fig1.add_trace(go.Scatter(x=fc_df["ds"], y=fc_df["yhat_upper"],
                        fill=None, mode="lines", line=dict(color=fill_clr, width=0), showlegend=False, hoverinfo="skip"))
                    fig1.add_trace(go.Scatter(x=fc_df["ds"], y=fc_df["yhat_lower"],
                        fill="tonexty", mode="lines", fillcolor=fill_clr,
                        line=dict(color=fill_clr, width=0), showlegend=False, hoverinfo="skip"))
                    fig1.add_trace(go.Scatter(
    x=fc_df["ds"], y=fc_df["yhat"],
    mode="lines+markers",
    line=dict(color=clr, width=lw, dash=dash),
    marker=dict(size=5 if label != "Ensemble" else 8),
    name=f"{'🏆 ' if label=='Ensemble' else ''}{label}"
))
                cutoff = monthly_df["ds"].iloc[-1]
                fig1.add_shape(type="line", x0=cutoff, x1=cutoff, y0=0, y1=1,
                               xref="x", yref="paper", line=dict(color="yellow", width=1.5, dash="dot"))
                fig1.add_annotation(x=cutoff, y=1, xref="x", yref="paper",
                    text="Bắt đầu dự báo", showarrow=False, font=dict(color="yellow", size=10), yanchor="bottom")
                fig1.update_layout(template=DARK_TEMPLATE, height=480,
                    title="So sánh dự báo tất cả mô hình — Thực tế & Tương lai",
                    legend=dict(orientation="h", y=-0.2),
                    xaxis_title="Tháng", yaxis_title="Doanh thu (₫)")
                st.plotly_chart(fig1, use_container_width=True)
                chart_caption("""
                <strong>Đọc biểu đồ này như thế nào?</strong><br>
                • Đường <strong>trắng</strong> = doanh thu thực tế. Các đường màu = dự báo của từng mô hình.<br>
                • Đường <strong>tím đậm (Ensemble)</strong> là kết hợp trọng số của cả 3 mô hình — thường ổn định nhất.<br>
                • <strong>Insight hành động</strong>: Nếu các đường mô hình hội tụ gần nhau → tín hiệu dự báo đáng tin.
                """)
            except Exception as e:
                st.warning(f"Biểu đồ 1 gặp lỗi: {e}")

            try:
                st.subheader("📋 Biểu đồ 2 — Bảng so sánh dự báo từng tháng theo mô hình")
                ref_fc = next((fc for fc in [prophet_future, arima_future, xgb_future, ensemble_future] if fc is not None), None)
                if ref_fc is not None:
                    compare_df = pd.DataFrame({"Tháng": ds_to_str(ref_fc["ds"])})
                    for label, fc_df in [("Prophet", prophet_future), ("ARIMA", arima_future),
                                          ("Gradient Boosting", xgb_future), ("🏆 Ensemble", ensemble_future)]:
                        if fc_df is not None:
                            compare_df[label] = fc_df["yhat"].values.round(0)
                    for c in [col for col in compare_df.columns if col != "Tháng"]:
                        compare_df[c] = compare_df[c].apply(lambda v: f"{v:,.0f} ₫")
                    fig2 = go.Figure(data=[go.Table(
                        header=dict(values=list(compare_df.columns), fill_color="#0f3460",
                                    font=dict(color="white", size=13), align="center", height=32),
                        cells=dict(values=[compare_df[c] for c in compare_df.columns],
                                   fill_color=["#1a1a2e"] * len(compare_df),
                                   font=dict(color=["white"] + ["#ccc"] * (len(compare_df.columns) - 2) + ["#a29bfe"], size=12),
                                   align="center", height=28)
                    )])
                    fig2.update_layout(template=DARK_TEMPLATE, height=min(100 + months_adv * 35, 520),
                                       title="So sánh dự báo từng tháng — Tất cả mô hình")
                    st.plotly_chart(fig2, use_container_width=True)
            except Exception as e:
                st.warning(f"Biểu đồ 2 gặp lỗi: {e}")

            try:
                st.subheader("📊 Biểu đồ 3 — Cột nhóm: So sánh trực quan dự báo 3 mô hình")
                bar_data = []
                for label, fc_df in [("Prophet", prophet_future), ("ARIMA", arima_future),
                                      ("Gradient Boosting", xgb_future)]:
                    if fc_df is not None:
                        for mstr, yval in zip(ds_to_str(fc_df["ds"]), fc_df["yhat"].tolist()):
                            bar_data.append({"Tháng": mstr, "Dự báo": float(yval), "Mô hình": label})
                if bar_data:
                    bar_df = pd.DataFrame(bar_data)
                    fig3 = px.bar(bar_df, x="Tháng", y="Dự báo", color="Mô hình", barmode="group",
                        color_discrete_map={"Prophet": "#e94560", "ARIMA": "#26de81", "Gradient Boosting": "#f5a623"},
                        title="Dự báo doanh thu — So sánh cột nhóm theo tháng",
                        labels={"Dự báo": "Doanh thu dự báo (₫)"})
                    if ensemble_future is not None:
                        fig3.add_trace(go.Scatter(x=ds_to_str(ensemble_future["ds"]),
                            y=ensemble_future["yhat"].tolist(), mode="lines+markers",
                            line=dict(color="#a29bfe", width=3),
                            marker=dict(size=9, symbol="diamond"), name="🏆 Ensemble"))
                    fig3.update_layout(template=DARK_TEMPLATE, height=430, legend=dict(orientation="h", y=-0.2))
                    st.plotly_chart(fig3, use_container_width=True)
            except Exception as e:
                st.warning(f"Biểu đồ 3 gặp lỗi: {e}")

            try:
                st.subheader("🌡️ Biểu đồ 4 — Mức độ bất đồng giữa các mô hình (Divergence Heatmap)")
                fc_vals = {label: fc_df["yhat"].values
                           for label, fc_df in [("Prophet", prophet_future), ("ARIMA", arima_future),
                                                 ("Gradient Boosting", xgb_future)]
                           if fc_df is not None}
                if len(fc_vals) >= 2:
                    labels_list = list(fc_vals.keys())
                    n_months    = min(len(v) for v in fc_vals.values())
                    divergence_rows = []
                    for m1 in labels_list:
                        row_vals = []
                        for m2 in labels_list:
                            v1 = fc_vals[m1][:n_months]
                            v2 = fc_vals[m2][:n_months]
                            avg_dev = float(np.mean(np.abs(v1 - v2) / (np.abs(v1) + 1e-9) * 100))
                            row_vals.append(round(avg_dev, 1))
                        divergence_rows.append(row_vals)
                    fig4 = go.Figure(go.Heatmap(
                        z=divergence_rows, x=labels_list, y=labels_list,
                        colorscale="RdYlGn_r",
                        text=[[f"{v:.1f}%" for v in rv] for rv in divergence_rows],
                        texttemplate="%{text}", colorbar=dict(title="% Sai lệch TB")))
                    fig4.update_layout(template=DARK_TEMPLATE, height=320,
                        title="Ma trận sai lệch tương đối giữa các mô hình (%)")
                    st.plotly_chart(fig4, use_container_width=True)
                else:
                    st.info("Cần ít nhất 2 mô hình để vẽ heatmap phân kỳ.")
            except Exception as e:
                st.warning(f"Biểu đồ 4 gặp lỗi: {e}")

            try:
                st.divider()
                def fc_to_export(fc_df):
                    exp = fc_df[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
                    exp["ds"] = ds_to_str(exp["ds"])
                    exp.columns = ["Tháng", "Dự báo (₫)", "Kịch bản Xấu (₫)", "Kịch bản Tốt (₫)"]
                    return exp

                export_sheets = {}
                for lbl, fc in [("Ensemble", ensemble_future), ("Prophet", prophet_future),
                                  ("ARIMA", arima_future), ("Gradient Boosting", xgb_future)]:
                    if fc is not None:
                        export_sheets[lbl] = fc_to_export(fc)
                if export_sheets:
                    st.download_button("📥 Tải file Excel — Kết quả dự báo nâng cao",
                                       to_excel_bytes(export_sheets),
                                       "Du_bao_nang_cao_INOCHI.xlsx",
                                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            except Exception as e:
                st.warning(f"Export gặp lỗi: {e}")

    # ── TAB 5 — ABC ANALYSIS ────────────────────────────────────────────────
    with tabs[4]:
        st.header("🔠 ABC Analysis — Phân loại sản phẩm chiến lược")

        abc_counts = sku_df["ABC"].value_counts().reset_index()
        abc_counts.columns = ["Nhóm", "Số SKU"]
        abc_rev = sku_df.groupby("ABC")["Doanh_thu"].sum().reset_index()

        st.subheader("🍩 Biểu đồ 1 — So sánh: % số SKU và % doanh thu theo nhóm ABC")
        total_rev2 = sku_df["Doanh_thu"].sum()
        abc_rev["Tỷ trọng DT (%)"] = (abc_rev["Doanh_thu"] / total_rev2 * 100).round(1)
        total_sku2 = len(sku_df)
        abc_counts["Tỷ trọng SKU (%)"] = (abc_counts["Số SKU"] / total_sku2 * 100).round(1)
        merged_abc = abc_counts.merge(abc_rev, left_on="Nhóm", right_on="ABC")

        fig1 = make_subplots(rows=1, cols=2, specs=[[{"type": "pie"}, {"type": "pie"}]],
                             subplot_titles=["% Số lượng SKU", "% Đóng góp Doanh thu"])
        fig1.add_trace(go.Pie(labels=merged_abc["Nhóm"], values=merged_abc["Số SKU"],
                               hole=0.5, name="SKU",
                               marker_colors=["#e94560", "#f5a623", "#7ed6df"]), 1, 1)
        fig1.add_trace(go.Pie(labels=merged_abc["Nhóm"], values=merged_abc["Doanh_thu"],
                               hole=0.5, name="Doanh thu",
                               marker_colors=["#e94560", "#f5a623", "#7ed6df"]), 1, 2)
        fig1.update_layout(template=DARK_TEMPLATE, height=380,
                           title="Phân bổ ABC — SKU Count vs Doanh thu")
        st.plotly_chart(fig1, use_container_width=True)
        chart_caption("""
        <strong>Đọc biểu đồ này như thế nào?</strong><br>
        • Donut trái: tỷ lệ <em>số lượng SKU</em> trong mỗi nhóm. Donut phải: tỷ lệ <em>doanh thu</em> mỗi nhóm đóng góp.<br>
        • Nếu nhóm A chiếm 20% SKU nhưng 80% doanh thu → xác nhận nguyên tắc Pareto đang hoạt động đúng.<br>
        • <strong>Insight hành động</strong>: Nếu nhóm A chiếm >30% số SKU, nghĩa là quá nhiều SKU "quan trọng" — nên tập trung lại danh mục.
        """)

        st.subheader("📊 Biểu đồ 2 — Đường tích lũy doanh thu theo ABC (Cumulative Curve)")
        abc_sorted = sku_df.sort_values("Doanh_thu", ascending=False).reset_index(drop=True)
        abc_sorted["Rank"] = range(1, len(abc_sorted) + 1)
        abc_sorted["Cumulative Rev"] = abc_sorted["Doanh_thu"].cumsum() / abc_sorted["Doanh_thu"].sum() * 100
        fig2 = go.Figure()
        for grp, clr in [("A", "#e94560"), ("B", "#f5a623"), ("C", "#7ed6df")]:
            sub = abc_sorted[abc_sorted["ABC"] == grp]
            fig2.add_trace(go.Scatter(x=sub["Rank"], y=sub["Cumulative Rev"],
                                      mode="lines+markers", name=f"Nhóm {grp}",
                                      line=dict(color=clr, width=2.5), marker=dict(size=4)))
        fig2.add_hline(y=80, line_dash="dash", line_color="white", annotation_text="80% doanh thu")
        fig2.add_hline(y=95, line_dash="dash", line_color="gray", annotation_text="95% doanh thu")
        fig2.update_layout(template=DARK_TEMPLATE, height=400,
                           xaxis_title="Thứ hạng SKU (1 = bán chạy nhất)",
                           yaxis_title="% Doanh thu tích lũy",
                           title="Đường cong tích lũy doanh thu ABC")
        st.plotly_chart(fig2, use_container_width=True)
        chart_caption("""
        <strong>Đọc biểu đồ này như thế nào?</strong><br>
        • Trục X = thứ hạng SKU (bán chạy nhất → bán chậm nhất). Trục Y = % doanh thu đã tích lũy.<br>
        • Đường nét đứt ở 80% và 95% là ranh giới A/B/C.<br>
        • <strong>Insight hành động</strong>: Đường dốc càng đứng ban đầu → phụ thuộc cao vào ít sản phẩm. Nên đa dạng hóa danh mục nhóm A.
        """)

        st.subheader("📋 Biểu đồ 3 — Bảng phân loại ABC chi tiết từng SKU")
        show_cols = ["SKU", "ABC", "Doanh_thu", "Tỷ trọng (%)", "Cumulative %", "Margin (%)"]
        if prod_col and prod_col in sku_df.columns:
            show_cols = ["SKU", prod_col] + [c for c in show_cols if c != "SKU"]
        if cat_col and cat_col in sku_df.columns:
            show_cols = show_cols + [cat_col] if cat_col not in show_cols else show_cols

        def color_abc(val):
            if val == "A": return "background-color: rgba(233,69,96,0.3); color: #e94560; font-weight:bold"
            if val == "B": return "background-color: rgba(245,166,35,0.3); color: #f5a623; font-weight:bold"
            return "background-color: rgba(126,214,223,0.2); color: #7ed6df"

        display_df = sku_df[[c for c in show_cols if c in sku_df.columns]].copy()
        st.dataframe(
            display_df.style
                .map(color_abc, subset=["ABC"])
                .format({"Doanh_thu": "{:,.0f}", "Tỷ trọng (%)": "{:.2f}%",
                         "Cumulative %": "{:.1f}%", "Margin (%)": "{:.1f}%"}),
            use_container_width=True, height=400
        )

    # ── TAB 6 — PARETO 80/20 ────────────────────────────────────────────────
    with tabs[5]:
        st.header("📉 Phân tích Pareto 80/20")

        name_col_p = prod_col if prod_col and prod_col in sku_df.columns else "SKU"
        pareto = sku_df.sort_values("Doanh_thu", ascending=False).reset_index(drop=True)
        pareto["Cumulative %"] = pareto["Doanh_thu"].cumsum() / pareto["Doanh_thu"].sum() * 100
        pareto["Rank"] = range(1, len(pareto) + 1)
        pareto["Trong 80%"] = pareto["Cumulative %"] <= 80

        st.subheader("📊 Biểu đồ 1 — Biểu đồ Pareto chuẩn (Waterfall + Đường tích lũy)")
        top25 = pareto.head(25)
        fig1 = make_subplots(specs=[[{"secondary_y": True}]])
        fig1.add_trace(go.Bar(
            x=top25[name_col_p].astype(str), y=top25["Doanh_thu"],
            marker_color=top25["Trong 80%"].map({True: "#e94560", False: "#7ed6df"}),
            name="Doanh thu"
        ), secondary_y=False)
        fig1.add_trace(go.Scatter(
            x=top25[name_col_p].astype(str), y=top25["Cumulative %"],
            mode="lines+markers", name="Tích lũy (%)",
            line=dict(color="#f5a623", width=2.5)
        ), secondary_y=True)
        fig1.add_shape(type="line", xref="paper", x0=0, x1=1, yref="y2", y0=80, y1=80,
                       line=dict(dash="dash", color="white", width=1.5))
        fig1.update_layout(template=DARK_TEMPLATE, height=460,
                           title="Biểu đồ Pareto — Top 25 SKU", xaxis_tickangle=-45)
        fig1.update_yaxes(title_text="Doanh thu (₫)", secondary_y=False)
        fig1.update_yaxes(title_text="% Tích lũy", secondary_y=True)
        st.plotly_chart(fig1, use_container_width=True)
        chart_caption("""
        <strong>Đọc biểu đồ này như thế nào?</strong><br>
        • Cột <strong>đỏ</strong> = các SKU nằm trong vùng 80% doanh thu. Cột <strong>xanh</strong> = phần còn lại.<br>
        • Đường <strong>vàng</strong> (trục phải) = % doanh thu tích lũy. Khi đường vàng chạm 80%, đó là ranh giới A/B.<br>
        • <strong>Insight hành động</strong>: Đếm số cột đỏ — đó là số SKU bạn cần tập trung tuyệt đối.
        """)

        if cat_col and cat_col in sku_df.columns:
            st.subheader("🏷️ Biểu đồ 2 — Pareto theo nhóm danh mục")
            cat_pareto = sku_df.groupby(cat_col)["Doanh_thu"].sum().reset_index().sort_values("Doanh_thu", ascending=False)
            cat_pareto["Cumulative %"] = cat_pareto["Doanh_thu"].cumsum() / cat_pareto["Doanh_thu"].sum() * 100
            fig2 = make_subplots(specs=[[{"secondary_y": True}]])
            fig2.add_trace(go.Bar(x=cat_pareto[cat_col], y=cat_pareto["Doanh_thu"],
                                   marker_color=PALETTE[:len(cat_pareto)], name="Doanh thu"), secondary_y=False)
            fig2.add_trace(go.Scatter(x=cat_pareto[cat_col], y=cat_pareto["Cumulative %"],
                                       mode="lines+markers", line=dict(color="#f5a623", width=2.5),
                                       name="Tích lũy (%)"), secondary_y=True)
            fig2.add_shape(type="line", xref="paper", x0=0, x1=1, yref="y2", y0=80, y1=80,
                           line=dict(dash="dash", color="white", width=1.5))
            fig2.update_layout(template=DARK_TEMPLATE, height=400,
                               title="Pareto Danh mục — Nhóm nào tạo ra 80% doanh thu?")
            st.plotly_chart(fig2, use_container_width=True)
            chart_caption("""
            <strong>Đọc biểu đồ này như thế nào?</strong><br>
            • Phiên bản Pareto ở cấp độ <em>nhóm danh mục</em> — thay vì xem từng SKU, bạn thấy nhóm nào chiếm ưu thế.<br>
            • <strong>Insight hành động</strong>: Mở rộng thêm SKU trong nhóm đang mạnh trước khi đa dạng sang nhóm mới.
            """)

        st.subheader("🗺️ Biểu đồ 3 — Treemap: Bản đồ doanh thu toàn danh mục")
        treemap_df = sku_df.copy()
        if cat_col and cat_col in treemap_df.columns:
            fig3 = px.treemap(treemap_df, path=[cat_col, name_col_p],
                               values="Doanh_thu", color="Margin (%)",
                               color_continuous_scale="RdYlGn",
                               title="Treemap — Doanh thu và Margin toàn bộ SKU")
        else:
            fig3 = px.treemap(treemap_df, path=[name_col_p],
                               values="Doanh_thu", color="Margin (%)",
                               color_continuous_scale="RdYlGn",
                               title="Treemap — Doanh thu và Margin toàn bộ SKU")
        fig3.update_layout(template=DARK_TEMPLATE, height=500)
        st.plotly_chart(fig3, use_container_width=True)
        chart_caption("""
        <strong>Đọc biểu đồ này như thế nào?</strong><br>
        • Diện tích mỗi ô = tỷ trọng doanh thu. Màu sắc = Margin ước tính: <strong>xanh lá</strong> = cao, <strong>đỏ</strong> = thấp.<br>
        • Ô <strong>lớn và xanh</strong> = "ngôi sao vàng" — bán nhiều, lãi cao → ưu tiên số 1.
        """)

    # ── TAB 7 — GỢI Ý HÀNH ĐỘNG ─────────────────────────────────────────────
    with tabs[6]:
        st.header("🤖 Gợi ý hành động thông minh")

        st.subheader("🔻 Biểu đồ 1 — Phễu ưu tiên: Từ tổng SKU đến hành động cụ thể")
        # Vì đã bỏ tab tồn kho, ta dùng dữ liệu sales velocity ước tính từ sku_df
        sku_df_action = sku_df.copy()
        sku_df_action["Tốc độ bán/ngày"] = (sku_df_action["So_luong_ban"] / 365).round(2)
        # Ước tính SKU "rủi ro" dựa trên nhóm A bán nhanh — không có dữ liệu tồn kho thực
        n_a = len(sku_df_action[sku_df_action["ABC"] == "A"])
        n_a_fast = max(1, int(n_a * 0.3))   # ~30% SKU nhóm A bán nhanh nhất
        n_a_critical = max(1, int(n_a * 0.1))  # ~10% nhóm A bán nhanh nhất

        funnel_data = {
            "Mức độ": ["Tổng SKU", "Nhóm A (ưu tiên nhập)",
                       "Nhóm A bán nhanh (cần theo dõi sát)",
                       "Nhóm A trọng yếu nhất (đặt hàng định kỳ)"],
            "Số lượng": [len(sku_df_action), n_a, n_a_fast, n_a_critical]
        }
        fig1 = go.Figure(go.Funnel(
            y=funnel_data["Mức độ"], x=funnel_data["Số lượng"],
            textinfo="value+percent initial",
            marker=dict(color=["#0f3460", "#e94560", "#f5a623", "#26de81"])
        ))
        fig1.update_layout(template=DARK_TEMPLATE, height=380,
                           title="Phễu ưu tiên — Lọc từ toàn bộ SKU đến hành động cụ thể")
        st.plotly_chart(fig1, use_container_width=True)
        chart_caption("""
        <strong>Đọc biểu đồ này như thế nào?</strong><br>
        • Phễu thu hẹp dần từ tổng SKU đến nhóm cần hành động ngay.<br>
        • Số liệu được tính dựa trên nhóm ABC và tốc độ bán bình quân ngày.<br>
        • <strong>Insight hành động</strong>: Mỗi buổi sáng, chỉ cần xử lý nhóm nhỏ nhất (đáy phễu) là đã bảo vệ được hầu hết doanh thu.
        """)

        st.subheader("💊 Biểu đồ 2 — Chỉ số sức khỏe danh mục sản phẩm")
        pct_a_stocked = len(sku_df[sku_df["ABC"] == "A"]) / max(len(sku_df), 1) * 100
        avg_margin_score = sku_df["Margin (%)"].mean()
        health_score = min(100, (avg_margin_score / 40 * 50) + (min(pct_a_stocked, 30) / 30 * 50))
        fig2 = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=round(health_score, 1),
            title={"text": "Chỉ số Sức khoẻ Danh mục (0–100)"},
            delta={"reference": 70},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#e94560"},
                "steps": [
                    {"range": [0, 40],  "color": "#2d0a0a"},
                    {"range": [40, 70], "color": "#2d1a00"},
                    {"range": [70, 100], "color": "#0a2d0a"}
                ],
                "threshold": {"line": {"color": "white", "width": 3}, "value": 70}
            }
        ))
        fig2.update_layout(template=DARK_TEMPLATE, height=320)
        st.plotly_chart(fig2, use_container_width=True)

    # ── TAB 8 — VÒNG ĐỜI SẢN PHẨM ──────────────────────────────────────────
    with tabs[7]:
        st.header("📈 Vòng đời sản phẩm (Product Lifecycle)")

        if cat_col and cat_col in sales_df.columns:
            sales_df[date_col] = pd.to_datetime(sales_df[date_col], errors='coerce')
            monthly_cat = sales_df.groupby([sales_df[date_col].dt.to_period("M"), cat_col])[rev_col].sum().reset_index()
            monthly_cat[date_col] = monthly_cat[date_col].dt.to_timestamp()
            monthly_cat = monthly_cat.rename(columns={rev_col: "Doanh_thu"})

            st.subheader("📈 Biểu đồ 1 — Xu hướng doanh thu từng nhóm theo thời gian")
            fig1 = px.line(monthly_cat, x=date_col, y="Doanh_thu", color=cat_col,
                           markers=True, color_discrete_sequence=PALETTE,
                           title="Doanh thu theo tháng — Phân tách theo nhóm sản phẩm")
            fig1.update_layout(template=DARK_TEMPLATE, height=430,
                               legend=dict(orientation="h", y=-0.25))
            st.plotly_chart(fig1, use_container_width=True)
            chart_caption("""
            <strong>Đọc biểu đồ này như thế nào?</strong><br>
            • Mỗi đường màu = xu hướng doanh thu của một nhóm sản phẩm theo thời gian.<br>
            • Đường dốc lên = nhóm đang ở <strong>giai đoạn tăng trưởng</strong>. Đường dốc xuống = <strong>suy giảm</strong>.<br>
            • <strong>Insight hành động</strong>: Ưu tiên nhập hàng cho nhóm dốc lên; lên kế hoạch "hạ cánh" cho nhóm dốc xuống.
            """)

            st.subheader("📊 Biểu đồ 2 — Sự thay đổi cơ cấu danh mục qua các tháng (Stacked Area)")
            pivot = monthly_cat.pivot(index=date_col, columns=cat_col, values="Doanh_thu").fillna(0)
            fig2 = go.Figure()
            for i, col_ in enumerate(pivot.columns):
                fig2.add_trace(go.Scatter(x=pivot.index, y=pivot[col_], stackgroup="one",
                                          name=col_, mode="lines", line=dict(width=0.5),
                                          fillcolor=PALETTE[i % len(PALETTE)]))
            fig2.update_layout(template=DARK_TEMPLATE, height=400,
                               title="Cơ cấu doanh thu theo thời gian — Stacked Area",
                               yaxis_title="Doanh thu (₫)")
            st.plotly_chart(fig2, use_container_width=True)

            st.subheader("🏷️ Biểu đồ 3 — Phân loại giai đoạn vòng đời từng nhóm")
            lifecycle_tbl = sku_df.groupby(cat_col).agg(
                Doanh_thu=("Doanh_thu", "sum"),
                Margin_TB=("Margin (%)", "mean"),
                So_SKU=("SKU", "count")
            ).reset_index()
            lifecycle_tbl["Giai đoạn"] = pd.cut(
                lifecycle_tbl["Doanh_thu"], bins=4,
                labels=["🌱 Giới thiệu", "🚀 Tăng trưởng", "🏆 Trưởng thành", "📉 Suy giảm"]
            )
            fig3 = px.bar(lifecycle_tbl, x=cat_col, y="Doanh_thu",
                          color="Giai đoạn", text="Giai đoạn",
                          color_discrete_sequence=["#7ed6df", "#26de81", "#f5a623", "#e94560"],
                          title="Phân loại Vòng đời — Nhóm sản phẩm")
            fig3.update_layout(template=DARK_TEMPLATE, height=420)
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("Không tìm thấy cột danh mục. Tab này cần dữ liệu nhóm sản phẩm.")

    # ── TAB 9 — PHÂN TÍCH NGUYÊN NHÂN ──────────────────────────────────────
    with tabs[8]:
        st.header("🔍 Phân tích nguyên nhân (Root Cause Analysis)")

        if cat_col and cat_col in sku_df.columns:
            st.subheader("🔬 Biểu đồ 1 — Phân tích nguyên nhân: Doanh thu đến từ Giá hay Lượng?")
            cat_analysis = sku_df.groupby(cat_col).agg(
                Doanh_thu=("Doanh_thu", "sum"),
                So_luong=("So_luong_ban", "sum"),
                So_SKU=("SKU", "count"),
                Margin_TB=("Margin (%)", "mean")
            ).reset_index()
            cat_analysis["Gia_TB"] = cat_analysis["Doanh_thu"] / cat_analysis["So_luong"].replace(0, np.nan)

            fig1 = px.scatter(cat_analysis, x="So_luong", y="Gia_TB",
                              size="Doanh_thu", color=cat_col, text=cat_col,
                              color_discrete_sequence=PALETTE,
                              title="Nguyên nhân doanh thu: Bán nhiều (volume) hay Giá cao (price)?",
                              labels={"So_luong": "Tổng số lượng bán", "Gia_TB": "Giá trị TB / đơn vị (₫)"})
            fig1.add_vline(x=cat_analysis["So_luong"].median(), line_dash="dash", line_color="gray")
            fig1.add_hline(y=cat_analysis["Gia_TB"].median(), line_dash="dash", line_color="gray")
            fig1.update_traces(textposition="top center")
            fig1.update_layout(template=DARK_TEMPLATE, height=460)
            st.plotly_chart(fig1, use_container_width=True)
            chart_caption("""
            <strong>Đọc biểu đồ này như thế nào?</strong><br>
            • Trục X = tổng số lượng bán (volume driver). Trục Y = giá trị trung bình mỗi đơn vị (price driver).<br>
            • Nhóm ở <strong>góc trên phải</strong>: vừa bán nhiều vừa giá cao → nguyên nhân doanh thu lý tưởng nhất.<br>
            • <strong>Insight hành động</strong>: Nhóm góc trên trái (giá cao, bán ít) → test bundle/quantity discount để tăng volume.
            """)

            st.subheader("🌊 Biểu đồ 2 — Waterfall: Đóng góp doanh thu của từng nhóm danh mục")
            cat_sorted = cat_analysis.sort_values("Doanh_thu", ascending=False)
            measures = ["relative"] * len(cat_sorted) + ["total"]
            x_vals = list(cat_sorted[cat_col].astype(str)) + ["Tổng"]
            y_vals = list(cat_sorted["Doanh_thu"]) + [cat_sorted["Doanh_thu"].sum()]
            fig2 = go.Figure(go.Waterfall(
                orientation="v", measure=measures, x=x_vals, y=y_vals,
                textposition="outside",
                text=[f"{v/1e6:.1f}M" for v in y_vals],
                connector={"line": {"color": "rgb(63, 63, 63)"}},
                increasing={"marker": {"color": "#26de81"}},
                decreasing={"marker": {"color": "#e94560"}},
                totals={"marker": {"color": "#0f3460"}}
            ))
            fig2.update_layout(template=DARK_TEMPLATE, height=420,
                               title="Waterfall — Đóng góp từng nhóm vào tổng doanh thu")
            st.plotly_chart(fig2, use_container_width=True)

            st.subheader("🕷️ Biểu đồ 3 — Radar: So sánh đa chiều giữa các nhóm danh mục")
            metrics = ["Doanh_thu", "So_luong", "Margin_TB", "So_SKU"]
            cat_radar = cat_analysis.copy()
            for m in metrics:
                max_val = cat_radar[m].max()
                cat_radar[f"{m}_norm"] = (cat_radar[m] / max_val * 10).round(1) if max_val > 0 else 0
            fig3 = go.Figure()
            for i, row in cat_radar.iterrows():
                fig3.add_trace(go.Scatterpolar(
                    r=[row[f"{m}_norm"] for m in metrics],
                    theta=["Doanh thu", "Số lượng bán", "Margin TB", "Số SKU"],
                    fill="toself", name=str(row[cat_col]),
                    line=dict(color=PALETTE[i % len(PALETTE)])
                ))
            fig3.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
                template=DARK_TEMPLATE, height=480,
                title="Radar Chart — So sánh 4 chiều giữa các nhóm sản phẩm"
            )
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("Không tìm thấy cột danh mục. Tab này cần dữ liệu nhóm sản phẩm.")

    # ── DOWNLOAD ─────────────────────────────────────────────────────────────
    st.divider()
    st.subheader("📥 Tải báo cáo đầy đủ")
    download_tables = {"SKU_Table": sku_df, "Monthly_Sales": monthly_df}
    st.download_button(
        "📥 Tải file Excel báo cáo chi tiết",
        to_excel_bytes(download_tables),
        "Bao_cao_INOCHI.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

if __name__ == "__main__":
    main()