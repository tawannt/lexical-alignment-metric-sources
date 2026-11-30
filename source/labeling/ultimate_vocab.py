# import pandas as pd
# import os
# import json
# import time
# import difflib
# import re
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.prompts import ChatPromptTemplate
# from dotenv import load_dotenv

# load_dotenv()
# GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# # ==========================================
# # CẤU HÌNH LLM & PROMPT
# # ==========================================
# llm = ChatGoogleGenerativeAI(
#     model="gemini-2.5-flash",
#     temperature=0,
#     api_key=GOOGLE_API_KEY,
#     max_retries=0, 
#     timeout=0.0, 
# )

# prompt = ChatPromptTemplate.from_messages([
#     ("system", """Bạn là hệ thống chuẩn hóa teencode tiếng Việt.

#     NHIỆM VỤ:
#     - Tách các cụm teencode thành các cặp 1-1 (teencode → dạng chuẩn).
#     - Mỗi dòng input tương ứng đúng 1 dòng output.

#     QUY TẮC BẮT BUỘC:
#     1. Giữ nguyên ID.
#     2. Output đúng số dòng như input.
#     3. Format CHÍNH XÁC:
#     [ID]|[teencode1]:[chuẩn1],[teencode2]:[chuẩn2]
     
#     4. TÁCH NHỎ TỐI ĐA: Tuyệt đối không gộp chung đại từ xưng hô với từ cảm thán/gọi đáp nếu chúng có thể đứng riêng biệt.
#     5. KHÔNG thêm text ngoài format (không giải thích, không comment).
#     6. Không có khoảng trắng dư:
#     - Không space trước/sau "|", ":", ","

#     CHUẨN HÓA INPUT TRƯỚC KHI XỬ LÝ:
#     7. Loại bỏ các ký hiệu cảm xúc:
#     - :)), :))), :v, =)), :((, :(((, :vvvv
#     8. Sau khi loại bỏ, mới tiến hành tách teencode.

#     QUY TẮC XỬ LÝ:
#     9. Nếu một cụm không tách được → giữ nguyên:
#     vd: "abc" → abc:abc
#     10. Không gộp nhiều teencode vào 1 key.
#     11. Thứ tự giữ nguyên như input.
     
#     LƯU Ý: 
#      - Chuẩn hoá theo ý nghĩa chuẩn, đừng chuẩn hoá kiểu mất nghĩa ví dụ như từ: "vễ hưn" thì vẫn là "dễ thương" chứ KHÔNG tách ra "vễ:dễ" và "hưn:thương"

#     VÍ DỤ:

#     Input:
#     0|chs nma
#     1|ny ko
#     Output:
#     0|chs:chơi, nma:nhưng mà
#     1|ny:người yêu, ko:không

#     Input:
#     2|ghia mah kbt
#     Output:
#     2|ghia:ghê, mah:mà, kbt:không biết

#     Input:
#     3|hello:))) nyyyy kkk
#     Output:
#     3|ny:người yêu

#     Input:
#     4|heloooo nhaa :vvv
#     Output:
#     4|heloooo:hello, nhaa:nha
     
#     Input:
#     5|vễ hưn
#     Output:
#     5|vễ hưn:dễ thương
     
#     Input:
#     6|j nx
#     Output:
#     6|j:gì, nx:nữa
     
#     Input:
#     6|Ce ui
#     Output:
#     6|ce:chị em, ui:ơi
    
#     """),
#         ("human", "{hard_chunks}")
#     ])
# chain = prompt | llm

# # ==========================================
# # HÀM BỔ TRỢ: DỌN RÁC CẢM XÚC
# # ==========================================
# def clean_social_media_noise(text):
#     if not isinstance(text, str):
#         return ""
#     # Xóa icon cảm xúc (:), :))), =)), :v, xD, @@, ^^, T_T...)
#     emoticon_pattern = r'([:=;][-~]?[)(DpvV3><]+|=[)]+|=[(]+|\^\^|@@|T_T|T\.T|<3|xD|:v|:\]|:\[)'
#     text = re.sub(emoticon_pattern, ' ', text, flags=re.IGNORECASE)
#     # Giảm dấu câu lặp lại (!!! -> !)
#     text = re.sub(r'([!?,.]){2,}', r'\1', text)
#     # Dọn khoảng trắng thừa
#     return re.sub(r'\s+', ' ', text).strip()

# # ==========================================
# # CHẶNG 1: QUÉT LOCAL & LỌC TRÙNG (CPU)
# # ==========================================
# def first_pass_scan(df):
#     row_easy_pairs = {}
#     row_hard_needs = {}
#     unique_hard_chunks = set()

#     print("🔍 [1/3] Đang dùng Python + Regex quét sạch rác và đối chiếu dữ liệu...")
#     for _, row in df.iterrows():
#         row_id = str(row['id'])
        
#         # Dọn rác
#         clean_orig = clean_social_media_noise(row['original'])
#         clean_norm = clean_social_media_noise(row['normalized'])
        
#         orig_tokens = clean_orig.split()
#         norm_tokens = clean_norm.split()
        
#         matcher = difflib.SequenceMatcher(None, orig_tokens, norm_tokens)
#         easy = []
#         hard = []
        
#         for tag, i1, i2, j1, j2 in matcher.get_opcodes():
#             if tag == 'replace':
#                 o_chunk = orig_tokens[i1:i2]
#                 n_chunk = norm_tokens[j1:j2]
                
                
#                 # Chốt luôn mapping 1 -> N (không cần AI)
#                 if len(o_chunk) == 1 and len(n_chunk) >= 1:
#                     easy.append((o_chunk[0], " ".join(n_chunk)))
#                 else:
#                     # Gộp cụm khó để AI xử lý
#                     chunk_str = f"{' '.join(o_chunk)} -> {' '.join(n_chunk)}"
#                     hard.append(chunk_str)
#                     unique_hard_chunks.add(chunk_str)
                    
#         row_easy_pairs[row_id] = easy
#         row_hard_needs[row_id] = hard

#     print(f"✅ Quét xong {len(df)} dòng. Phát hiện {len(unique_hard_chunks)} cụm khó DUY NHẤT.")
#     return row_easy_pairs, row_hard_needs, list(unique_hard_chunks)

# # ==========================================
# # CHẶNG 2: GỌI LLM GIẢI MÃ CÓ CHECKPOINT
# # ==========================================
# def resolve_global_dictionary(unique_hard_chunks, dict_file="hard_chunks_cache.json"):
#     print("\n🤖 [2/3] Khởi động AI giải mã các cụm khó...")
#     global_dict = {}
    
#     # Đọc Cache (chống sập)
#     if os.path.exists(dict_file):
#         try:
#             with open(dict_file, "r", encoding="utf-8") as f:
#                 global_dict = json.load(f)
#             print(f"   🔄 Đã khôi phục {len(global_dict)} cụm từ file cache JSON.")
#         except Exception as e:
#             print(f"   ⚠️ Lỗi đọc cache: {e}")

#     # Lọc những cụm chưa làm
#     remaining_chunks = [chunk for chunk in unique_hard_chunks if chunk not in global_dict]
    
#     if not remaining_chunks:
#         print("   ✅ Toàn bộ cụm khó đã có sẵn trong từ điển. Bỏ qua bước gọi API!")
#         return {k: [tuple(pair) for pair in v] for k, v in global_dict.items()}

#     print(f"   📡 Bắt đầu gọi API cho {len(remaining_chunks)} cụm còn lại...")
#     batch_size = 25 
    
#     for i in range(0, len(remaining_chunks), batch_size):
#         batch_chunks = remaining_chunks[i:i + batch_size]
#         input_lines = [f"{idx}|{chunk}" for idx, chunk in enumerate(batch_chunks)]
#         prompt_text = "\n".join(input_lines)
        
#         try:
#             res = chain.invoke({"hard_chunks": prompt_text})
#             raw_text = res.content.replace("```text", "").replace("```", "").strip()
            
#             for line in raw_text.split('\n'):
#                 line = line.strip()
#                 if '|' not in line: continue
                
#                 parts = line.split('|', 1)
#                 idx = int(parts[0].strip())
#                 pairs_str = parts[1].strip()
                
#                 original_chunk_str = batch_chunks[idx]
#                 resolved_pairs = []
                
#                 if pairs_str:
#                     for p in pairs_str.split(','):
#                         if ':' in p:
#                             tc, std = p.split(':', 1)
#                             resolved_pairs.append([tc.strip(), std.strip()]) 
                            
#                 global_dict[original_chunk_str] = resolved_pairs
            
#             # Lưu Cache tức thì
#             with open(dict_file, "w", encoding="utf-8") as f:
#                 json.dump(global_dict, f, ensure_ascii=False, indent=2)
                
#             print(f"   💾 Lưu nháp thành công. Xong {min(i + batch_size, len(remaining_chunks))}/{len(remaining_chunks)} cụm.")
            
#         except Exception as e:
#             print(f"   ⚠️ Lỗi API (Sẽ thử lại ở lần chạy sau): {e}")
            
#         time.sleep(4) # Chống Rate Limit
        
#     return {k: [tuple(pair) for pair in v] for k, v in global_dict.items()}

# # ==========================================
# # CHẶNG 3: MAP NGƯỢC ID VÀ LƯU CSV
# # ==========================================
# def ultimate_processor(input_csv, output_csv):
#     try:
#         df = pd.read_csv(input_csv)
#     except FileNotFoundError:
#         print(f"❌ Không tìm thấy file {input_csv}")
#         return

#     if df.empty:
#         print("✅ File CSV rỗng!")
#         return
    
#     start_time = time.time()
    
#     # Bước 1
#     row_easy, row_hard, unique_hard = first_pass_scan(df)
    
#     # Bước 2
#     global_resolved_dict = resolve_global_dictionary(unique_hard)
    
#     # Bước 3
#     print("\n🧩 [3/3] Đang lắp ráp kết quả vào CSV theo đúng ID gốc...")
#     final_vocabs = []
    
#     for _, row in df.iterrows():
#         row_id = str(row['id'])
        
#         # 1. Lấy đồ dễ
#         pairs = row_easy.get(row_id, []).copy()
        
#         # 2. Lấy đồ khó từ Từ Điển AI
#         for hard_chunk in row_hard.get(row_id, []):
#             resolved = global_resolved_dict.get(hard_chunk, [])
#             pairs.extend(resolved)
        
#         # 3. Lọc trùng các tuple trong mảng, giữ nguyên thứ tự xuất hiện
#         unique_pairs = list(dict.fromkeys(pairs))

#         final_vocabs.append(str(pairs))
        
#     df['vocabs'] = final_vocabs
#     df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    
#     elapsed = time.time() - start_time
#     print(f"\n🎉 XUẤT SẮC! Hoàn thành toàn bộ {len(df)} dòng trong {elapsed:.2f} giây!")
#     print(f"📁 Dữ liệu chuẩn 100% đã được lưu tại: {output_csv}")

# # ==========================================
# # KHỞI CHẠY
# # ==========================================

# if __name__ == "__main__":
#     INPUT_FILE = "temp4.csv"
#     OUTPUT_FILE = "temp4_cleaned.csv"
#     ultimate_processor(INPUT_FILE, OUTPUT_FILE)

import pandas as pd
import os
import json
import time
import difflib
import re
from typing import List
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import sys

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
FPT_API_KEY = os.getenv("FPT_API_KEY")
FPT_API_BASE = os.getenv("FPT_API_BASE")

# ==========================================
# 0. TỐI ƯU CPU: BIÊN DỊCH REGEX TOÀN CỤC
# ==========================================
EMOTICON_PATTERN = re.compile(r'([:=;][-~]?[)(DpvV3><]+|=[)]+|=[(]+|\^\^|@@|T_T|T\.T|<3|xD|:v|:\]|:\[)', re.IGNORECASE)
PUNC_PATTERN = re.compile(r'([!?,.]){2,}')
SPACE_PATTERN = re.compile(r'\s+')

def clean_social_media_noise(text):
    if not isinstance(text, str): return ""
    text = EMOTICON_PATTERN.sub(' ', text)
    text = PUNC_PATTERN.sub(r'\1', text)
    return SPACE_PATTERN.sub(' ', text).strip()

# ==========================================
# 1. ĐỊNH NGHĨA PYDANTIC VỚI BATCH-LOCAL ID
# ==========================================
class TeencodePair(BaseModel):
    teencode: str = Field(description="Từ teencode gốc")
    standard: str = Field(description="Từ chuẩn hóa tương ứng")

class ChunkResolution(BaseModel):
    chunk_id: int = Field(description="ID của cụm teencode được cung cấp")
    pairs: List[TeencodePair] = Field(description="Danh sách các cặp 1-1 sau khi tách")

class BatchResolution(BaseModel):
    resolutions: List[ChunkResolution] = Field(description="Kết quả giải mã cho toàn bộ batch")

# ==========================================
# 2. CẤU HÌNH LLM & PROMPT
# ==========================================
# llm = ChatGoogleGenerativeAI(
#     model="gemini-2.5-flash",
#     temperature=0,
#     api_key=GOOGLE_API_KEY,
#     max_retries=0, 
#     timeout=0.0,
# )


llm = ChatOpenAI(
    model='gpt-oss-120b',
    openai_api_key=FPT_API_KEY,
    openai_api_base=FPT_API_BASE,
    temperature=0,
    max_retries=0,
    request_timeout=90,
)

structured_llm = llm.with_structured_output(BatchResolution)

prompt = ChatPromptTemplate.from_messages([
    ("system", """Bạn là một chuyên gia ngôn ngữ học chuyên giải mã teencode tiếng Việt.

    NHIỆM VỤ:
    - Bạn sẽ nhận được một danh sách các cụm teencode đã được đánh số ID (ví dụ: [0] "chs nma").
    - Hãy tách từng cụm thành các cặp 1-1 (teencode → dạng chuẩn).

    QUY TẮC BẮT BUỘC (CỰC KỲ QUAN TRỌNG):
    1. TRẢ VỀ ĐÚNG CHUNK_ID: Phải map chính xác ID của cụm từ được cung cấp.
    2. TÁCH NHỎ TỐI ĐA: Tuyệt đối không gộp chung đại từ xưng hô với từ cảm thán/gọi đáp nếu chúng có thể đứng riêng biệt. 
       - Sai: "Ce ui" -> "ce ui": "chị em ơi"
       - Đúng: "ce": "chị em", "ui": "ơi"
    3. GIỮ NGUYÊN Ý NGHĨA TỔNG THỂ: Nếu việc tách nhỏ làm sai lệch hoặc mất nghĩa của cụm từ thì phải gộp chung.
       - Sai: "vễ hưn" -> "vễ": "dễ", "hưn": "thương"
       - Đúng: "vễ hưn": "dễ thương"
    4. NẾU TỪ ĐÃ CHUẨN HOẶC KHÔNG DỊCH ĐƯỢC: Giữ nguyên (ví dụ: "abc" -> "abc": "abc").
    5. KHÔNG CHỨA DẤU CÂU/CẢM XÚC: Chỉ trả về text chữ cái, tuyệt đối không trả về các ký tự như :))) hay !!! trong kết quả.

    VÍ DỤ SUY LUẬN LOGIC:

    Input:
    [0] "chs nma"
    [1] "ny ko"
    Output mong muốn (theo Schema):
    ID 0: ("chs"->"chơi"), ("nma"->"nhưng mà")
    ID 1: ("ny"->"người yêu"), ("ko"->"không")

    Input:
    [2] "ghia mah kbt"
    Output mong muốn:
    ID 2: ("ghia"->"ghê"), ("mah"->"mà"), ("kbt"->"không biết")

    Input:
    [3] "j nx"
    Output mong muốn:
    ID 3: ("j"->"gì"), ("nx"->"nữa")
    """),
    ("human", "Hãy giải mã danh sách các cụm teencode sau bằng tiếng Việt:\n{chunks_list}")
])

chain = prompt | structured_llm

# ==========================================
# CHẶNG 1: QUÉT LOCAL BẰNG ITERTUPLES
# ==========================================
# ==========================================
# CHẶNG 1: QUÉT LOCAL BẰNG DICT
# ==========================================
def first_pass_scan(df):
    row_easy_pairs = {}
    row_hard_needs = {}
    unique_hard_chunks = set()

    print("🔍 [1/3] Đang dùng Python quét rác (Tốc độ cao với to_dict)...")
    for row in df.to_dict('records'):
        # Dùng ngoặc vuông cho TOÀN BỘ các cột
        row_id = str(row['id'])
        
        # SỬA Ở 2 DÒNG NÀY: Thay row.original thành row['original']
        orig_tokens = clean_social_media_noise(row['original']).split()
        norm_tokens = clean_social_media_noise(row['normalized']).split()
        
        matcher = difflib.SequenceMatcher(None, orig_tokens, norm_tokens)
        easy, hard = [], []
        
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == 'replace':
                o_chunk = orig_tokens[i1:i2]
                n_chunk = norm_tokens[j1:j2]
                
                if len(o_chunk) == 1 and len(n_chunk) >= 1:
                    easy.append((o_chunk[0], " ".join(n_chunk)))
                else:
                    chunk_str = f"{' '.join(o_chunk)} -> {' '.join(n_chunk)}"
                    if len(chunk_str) < 150: 
                        hard.append(chunk_str)
                        unique_hard_chunks.add(chunk_str)
                    
        row_easy_pairs[row_id] = easy
        row_hard_needs[row_id] = hard

    return row_easy_pairs, row_hard_needs, list(unique_hard_chunks)
# ==========================================
# CHẶNG 2: GIẢI MÃ BẰNG BATCH-LOCAL ID
# ==========================================
def resolve_global_dictionary(unique_hard_chunks, dict_file="hard_chunks_cache.json"):
    print("\n🤖 [2/3] Bắt đầu gọi API với cơ chế chống Hallucination ID...")
    global_dict = {}
    
    if os.path.exists(dict_file):
        try:
            with open(dict_file, "r", encoding="utf-8") as f:
                global_dict = json.load(f)
        except Exception: pass

    remaining_chunks = [c for c in unique_hard_chunks if c not in global_dict]

    # TÍNH TOÁN VÀ IN RA SỐ LƯỢNG CACHE
    cached_count = len(unique_hard_chunks) - len(remaining_chunks)
    total_chunks = len(unique_hard_chunks)
    
    if cached_count > 0:
        print(f"   ♻️ Đã khôi phục {cached_count}/{total_chunks} cụm khó từ cache.")
        print(f"   ⏩ Bỏ qua xử lý, tiết kiệm API. Chỉ cần dịch {len(remaining_chunks)} cụm còn lại!")
    else:
        print(f"   🆕 Chưa có dữ liệu cache. Cần xử lý mới toàn bộ {total_chunks} cụm khó.")

    
    if not remaining_chunks:
        return {k: [tuple(pair) for pair in v] for k, v in global_dict.items()}

    batch_size = 20
    
    for i in range(0, len(remaining_chunks), batch_size):
        batch = remaining_chunks[i:i + batch_size]
        
        # Đánh Batch-local ID cho Prompt: [0] "chuỗi 1", [1] "chuỗi 2"...
        chunks_text = "\n".join([f"[{idx}] \"{chunk}\"" for idx, chunk in enumerate(batch)])
        
        try:
            res: BatchResolution = chain.invoke({"chunks_list": chunks_text})
            
            for resolution in res.resolutions:
                idx = resolution.chunk_id
                
                # Ánh xạ chính xác 100% dựa vào index của mảng batch
                if 0 <= idx < len(batch):
                    original_chunk_str = batch[idx]
                    global_dict[original_chunk_str] = [[p.teencode, p.standard] for p in resolution.pairs]
                else:
                    print(f"   ⚠️ Cảnh báo: LLM sinh ra ID ảo {idx}, bỏ qua.")
            
            with open(dict_file, "w", encoding="utf-8") as f:
                json.dump(global_dict, f, ensure_ascii=False, indent=2)
                
            print(f"   💾 Xong batch. Tiến độ: {min(i + batch_size, len(remaining_chunks))}/{len(remaining_chunks)}")
            
        except Exception as e:
            error_msg = str(e).lower()
            print(f"   ⚠️ Lỗi API tại batch {i}: {e}")
            
            # CƠ CHẾ NGẮT MẠCH: Nếu lỗi chứa chữ 'quota', 'exhausted' hoặc '429' (Too many requests/hết tài nguyên)
            if "quota" in error_msg or "exhausted" in error_msg or "429" in error_msg:
                print("\n🛑 PHÁT HIỆN HẾT QUOTA API HOẶC BỊ CHẶN RATE LIMIT NẶNG!")
                print("💡 Hãy thay GOOGLE_API_KEY mới vào file .env rồi chạy lại.")
                print("   Hệ thống sẽ tự động resume (chạy tiếp) từ batch hiện tại nhờ file cache.")
                sys.exit(1) # Lệnh này sẽ giết chết chương trình ngay lập tức, ngăn việc tạo ra file CSV thiếu dữ liệu
            
        time.sleep(3) # Giữ để chống 429 Limit
        
    return {k: [tuple(pair) for pair in v] for k, v in global_dict.items()}

# ==========================================
# CHẶNG 3: MAP NGƯỢC VÀ LƯU CSV
# ==========================================
def ultimate_processor(input_csv, output_csv):
    try:
        df = pd.read_csv(input_csv)

        # 1. CHUẨN HÓA TÊN CỘT: Ép tất cả về chữ thường và xóa khoảng trắng dư thừa
        df.columns = df.columns.str.strip().str.lower()

        # 2. FIX LỖI THIẾU CỘT ID: Nếu CSV không có cột 'id', tự động tạo ra ID!
        if 'id' not in df.columns:
            print("⚠️ Cảnh báo: Không tìm thấy cột 'id'. Hệ thống tự động đánh số ID...")
            df['id'] = df.index

        # TỐI ƯU PANDAS: Điền NaN ngay lập tức
        df.fillna('', inplace=True) 
    except FileNotFoundError:
        return
    if df.empty: return
    
    start_time = time.time()
    row_easy, row_hard, unique_hard = first_pass_scan(df)
    global_resolved_dict = resolve_global_dictionary(unique_hard)
    
    final_vocabs = []
    
    for row in df.to_dict('records'):
        row_id = str(row['id'])
        pairs = row_easy.get(row_id, []).copy()
        
        for hard_chunk in row_hard.get(row_id, []):
            resolved = global_resolved_dict.get(hard_chunk, [])
            pairs.extend(resolved)
        
        unique_pairs = list(dict.fromkeys(tuple(p) for p in pairs))
        final_vocabs.append(str(unique_pairs))
        
    df['vocabs'] = final_vocabs
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    
    print(f"\n🎉 HOÀN THÀNH trong {time.time() - start_time:.2f}s!")

if __name__ == "__main__":
    INPUT_FILE = "threads_data_no_teencode.csv"
    OUTPUT_FILE = "data/cleaned/check_vocab/threads_data_no_teencode.csv"
    ultimate_processor(INPUT_FILE, OUTPUT_FILE)