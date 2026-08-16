import streamlit as st
import pandas as pd
from google import genai


# ==========================================
# CẤU HÌNH STREAMLIT
# ==========================================

st.set_page_config(
    page_title="Fashion AI",
    page_icon="👕",
    layout="centered"
)


# ==========================================
# GIAO DIỆN
# ==========================================

st.title("👕 Fashion AI")
st.write("AI tư vấn thời trang và outfit cho bạn.")


# ==========================================
# ĐỌC DATASET
# ==========================================

DATA_PATH = "data_labels.csv"


@st.cache_data
def load_data():

    df = pd.read_csv(
        DATA_PATH,
        encoding="latin-1"
    )

    return df


# ==========================================
# LÀM SẠCH DATA
# ==========================================

def clean_data(df):

    df = df.dropna(how="all")
    df = df.drop_duplicates()
    df = df.fillna("unknown")

    if "productDisplayName" in df.columns:
        df = df.rename(
            columns={
                "productDisplayName": "name"
            }
        )

    if "articleType" in df.columns:
        df = df.rename(
            columns={
                "articleType": "type"
            }
        )

    df = df.drop(
        columns=["year"],
        errors="ignore"
    )

    return df


# ==========================================
# LOAD DATA
# ==========================================

try:

    df = load_data()
    df = clean_data(df)

except Exception as e:

    st.error(
        f"Không thể đọc dataset: {e}"
    )

    st.stop()


# ==========================================
# KIỂM TRA CỘT
# ==========================================

required_columns = [
    "id",
    "gender",
    "masterCategory",
    "subCategory",
    "baseColour",
    "season",
    "usage"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:

    st.error(
        f"Dataset thiếu cột: {missing_columns}"
    )

    st.stop()


fashion_data = df[required_columns].copy()


# ==========================================
# GEMINI API
# ==========================================

if "GEMINI_API_KEY" not in st.secrets:

    st.warning(
        "Chưa có GEMINI_API_KEY. "
        "Hãy cấu hình API Key trước khi sử dụng AI."
    )

    st.stop()


client = genai.Client(
    api_key=st.secrets["GEMINI_API_KEY"]
)

MODEL_NAME = "gemini-3.6-flash"


# ==========================================
# TÌM SẢN PHẨM
# ==========================================

def search_products(
    gender=None,
    colour=None,
    usage=None,
    season=None,
    limit=10
):

    result = fashion_data.copy()

    if gender:

        result = result[
            result["gender"]
            .astype(str)
            .str.lower()
            == gender.lower()
        ]

    if colour:

        result = result[
            result["baseColour"]
            .astype(str)
            .str.lower()
            == colour.lower()
        ]

    if usage:

        result = result[
            result["usage"]
            .astype(str)
            .str.lower()
            == usage.lower()
        ]

    if season:

        result = result[
            result["season"]
            .astype(str)
            .str.lower()
            == season.lower()
        ]

    return result.head(limit)


# ==========================================
# AI FASHION
# ==========================================

def fashion_ai(user_question, products):

    product_text = ""

    for _, product in products.iterrows():

        product_text += f"""
- Danh mục: {product['masterCategory']}
- Loại sản phẩm: {product['subCategory']}
- Giới tính: {product['gender']}
- Màu sắc: {product['baseColour']}
- Mùa: {product['season']}
- Cách sử dụng: {product['usage']}

"""

    prompt = f"""
Bạn là AI tư vấn thời trang.

Hãy trả lời bằng tiếng Việt,
ngắn gọn và dễ hiểu.

Câu hỏi của người dùng:
{user_question}

Các sản phẩm phù hợp trong dữ liệu:
{product_text}

Yêu cầu:
- Không hiển thị ID sản phẩm.
- Không nhắc đến dữ liệu hoặc database.
- Hãy gọi sản phẩm bằng tên dễ hiểu dựa trên danh mục.
- Ví dụ:
  "Bạn có thể chọn áo thun nam màu đen."
- Nếu phù hợp, hãy nói rõ:
  + Loại sản phẩm
  + Giới tính
  + Màu sắc
  + Cách sử dụng
- Trả lời khoảng 3-5 câu.
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text


# ==========================================
# CHAT HISTORY
# ==========================================

if "messages" not in st.session_state:

    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.write(
            message["content"]
        )


# ==========================================
# CHAT INPUT
# ==========================================

question = st.chat_input(
    "Bạn muốn mặc gì hôm nay?"
)


if question:

    # Hiển thị câu hỏi
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):

        st.write(question)


    # Lấy sản phẩm
    products = search_products(
        limit=10
    )


    # AI trả lời
    with st.chat_message("assistant"):

        with st.spinner(
            "Đang tư vấn..."
        ):

            try:

                answer = fashion_ai(
                    question,
                    products
                )

                st.write(answer)

            except Exception as e:

                answer = (
                    "Xin lỗi, hiện tại AI "
                    "không thể trả lời."
                )

                st.error(
                    f"Lỗi: {e}"
                )


    # Lưu câu trả lời
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )