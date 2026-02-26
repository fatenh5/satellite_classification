import streamlit as st
import rasterio
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import tempfile
from rasterio.transform import from_origin

# -----------------------------
# إعداد صفحة Streamlit
# -----------------------------
st.set_page_config(page_title="تصنيف الصور الفضائية", layout="wide")
st.title("🛰️ تصنيف الصور الفضائية باستخدام Decision Tree")

# Sidebar: معلومات عن النموذج
st.sidebar.header("حول النموذج")
st.sidebar.write("""
نموذج Decision Tree لتصنيف الصور الفضائية:
- ثلاث فئات: مناطق عمرانية، زراعية، ومساحات مائية
- يعتمد على ثلاث باندات يتم اختيارها من قبل المستخدم
- النموذج مدرب مسبقاً باستخدام بيانات تدريب محددة
""")

# -----------------------------
# رفع نموذج Decision Tree
# -----------------------------
uploaded_model = st.file_uploader("اختر ملف النموذج المدرب (model.pkl)", type=["pkl"])
model = None
if uploaded_model is not None:
    model = joblib.load(uploaded_model)
    st.success("✅ تم تحميل النموذج بنجاح!")

# -----------------------------
# رفع صورة GeoTIFF
# -----------------------------
uploaded_file = st.file_uploader("اختر صورة GeoTIFF للتصنيف", type=["tif", "tiff"])

if uploaded_file is not None:
    with rasterio.open(uploaded_file) as src:
        image = src.read()  # قراءة كل الباندات
        st.write("أبعاد الصورة:", image.shape)  # bands, height, width
        crs = src.crs
        transform = src.transform

    # -----------------------------
    # عرض الصورة الأصلية RGB
    # -----------------------------
    if image.shape[0] >= 3:
        # استخدام الباندات 4,3,2 (مثال) أو يمكنك تغييرها
        rgb = np.stack([image[3-1], image[2-1], image[1-1]], axis=2)
        rgb_norm = rgb / np.max(rgb)  # تطبيع بين 0 و1
        plt.figure(figsize=(6,6))
        plt.title("الصورة الأصلية (RGB)")
        plt.imshow(rgb_norm)
        plt.axis('off')
        plt.tight_layout()
        st.pyplot(plt)

    # -----------------------------
    # اختيار الباندات للتصنيف
    # -----------------------------
    st.subheader("اختر ثلاث باندات للتصنيف (مثل RGB)")
    bands_options = list(range(1, image.shape[0]+1))
    band_r = st.selectbox("الباند الأحمر (R)", bands_options, index=3)
    band_g = st.selectbox("الباند الأخضر (G)", bands_options, index=2)
    band_b = st.selectbox("الباند الأزرق (B)", bands_options, index=1)

    # -----------------------------
    # زر لتشغيل التصنيف
    # -----------------------------
    if st.button("ابدأ التصنيف"):
        if model is None:
            st.error("❌ يجب تحميل النموذج أولاً!")
        else:
            # تحويل الصورة إلى مصفوفة (height*width, 3)
            height, width = image.shape[1], image.shape[2]
            X = np.stack([image[band_r-1], image[band_g-1], image[band_b-1]], axis=2)
            X_reshaped = X.reshape(-1, 3)
            st.write("أبعاد البيانات بعد إعادة التشكيل:", X_reshaped.shape)

            # -----------------------------
            # التصنيف باستخدام النموذج
            # -----------------------------
            y_pred = model.predict(X_reshaped)
            # إعادة ترقيم الفئات لتبدأ من 0 (لـ cmap و legend)
            y_pred_image = (y_pred - 1).reshape(height, width)

            # -----------------------------
            # عرض الصورة المصنفة
            # -----------------------------
            st.subheader("النتيجة: الصورة المصنفة")
            plt.figure(figsize=(6,6))
            plt.imshow(y_pred_image, cmap=plt.cm.get_cmap("tab10", 3))  # 3 فئات
            plt.axis('off')
            plt.tight_layout()
            st.pyplot(plt)

            # -----------------------------
            # Legend للفئات
            # -----------------------------
            st.subheader("Legend (الفئات)")
            legend_labels = ["Urban", "Agriculture", "Water"]
            colors = ["blue", "orange", "green"]
            patches = [mpatches.Patch(color=colors[i], label=legend_labels[i]) for i in range(3)]
            plt.figure(figsize=(3,1))
            plt.legend(handles=patches, loc='center', fontsize=10)
            plt.axis('off')
            st.pyplot(plt)

            # -----------------------------
            # زر حفظ الصورة المصنفة للتنزيل
            # -----------------------------
            if st.button("حفظ الصورة المصنفة للتنزيل"):
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".tif").name
                with rasterio.open(
                    temp_file,
                    'w',
                    driver='GTiff',
                    height=y_pred_image.shape[0],
                    width=y_pred_image.shape[1],
                    count=1,
                    dtype=y_pred_image.dtype,
                    crs=crs,
                    transform=transform
                ) as dst:
                    dst.write(y_pred_image, 1)
                st.success("✅ تم حفظ الصورة المصنفة!")
                st.download_button("⬇️ تنزيل الصورة المصنفة", temp_file, file_name="classified.tif")