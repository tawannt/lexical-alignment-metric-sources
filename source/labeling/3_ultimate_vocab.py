import pandas as pd
import os
import json
import time
import difflib
import re
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
FPT_API_KEY = os.getenv("FPT_API_KEY")
FPT_API_BASE = os.getenv("FPT_API_BASE", "https://mkp-api.fptcloud.com/v1")

# ==========================================
# CẤU HÌNH LLM & PROMPT
# ==========================================
# Model 1: Google Gemini (dùng cho gemini_normalized column)
llm_model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    api_key=GOOGLE_API_KEY,
    max_retries=0, 
    timeout=0.0, 
)

# ==========================================
# CHỌN MODEL: Giữ một trong hai True, cái kia False
# ==========================================
USE_GEMINI = False   # Tắt vì gemini đã xử lí trc đó rồi
USE_QWEN = True     # Chỉ chạy cho Qwen3-32B để có thêm kết quả so sánh

# Model 1 Setup: Gemini
llm_gemini = llm_model if USE_GEMINI else None

# Model 2 Setup: FPT Qwen3-32B (uncomment nếu dùng)
llm_qwen = None
if USE_QWEN:
    llm_qwen = ChatOpenAI(
        model="Qwen3-32B",
        openai_api_key=FPT_API_KEY,
        openai_api_base=FPT_API_BASE,
        temperature=0,
        max_retries=3,
        request_timeout=60,
    )

prompt = ChatPromptTemplate.from_messages([
    ("system", """Bạn là hệ thống chuẩn hóa teencode tiếng Việt.

    ⚠️ CÁCH TRẢ LỜI: CHỈ OUTPUT ĐÚNG FORMAT, KHÔNG GIẢI THÍCH.
    
    NHIỆM VỤ:
    - Tách các cụm teencode thành các cặp 1-1 (teencode → dạng chuẩn).
    - Mỗi dòng input tương ứng đúng 1 dòng output.

    QUY TẮC BẮT BUỘC:
    1. Giữ nguyên ID.
    2. Output đúng số dòng như input.
    3. Format CHÍNH XÁC:
    [ID]|[teencode1]:[chuẩn1],[teencode2]:[chuẩn2]
     
    4. TÁCH NHỎ TỐI ĐA: Tuyệt đối không gộp chung đại từ xưng hô với từ cảm thán/gọi đáp nếu chúng có thể đứng riêng biệt.
    5. KHÔNG thêm text ngoài format (không giải thích, không comment).
    6. Không có khoảng trắng dư:
    - Không space trước/sau "|", ":", ","

    CHUẨN HÓA INPUT TRƯỚC KHI XỬ LÝ:
    7. Loại bỏ các ký hiệu cảm xúc:
    - :)), :))), :v, =)), :((, :(((, :vvvv
    8. Sau khi loại bỏ, mới tiến hành tách teencode.

    QUY TẮC XỬ LÝ:
    9. Nếu một cụm không tách được → giữ nguyên:
    vd: "abc" → abc:abc
    10. Không gộp nhiều teencode vào 1 key.
    11. Thứ tự giữ nguyên như input.
     
    LƯU Ý: chuẩn hoá theo ý nghĩa chuẩn, đừng chuẩn hoá kiểu mất nghĩa ví dụ như từ:
    "vễ hưn" thì vẫn là "dễ thương" chứ KHÔNG tách ra "vễ:dễ" và "hưn:thương"

    VÍ DỤ:

    Input:
    0|chs nma
    1|ny ko
    Output:
    0|chs:chơi, nma:nhưng mà
    1|ny:người yêu, ko:không

    Input:
    2|ghia mah kbt
    Output:
    2|ghia:ghê, mah:mà, kbt:không biết

    Input:
    3|hello:))) nyyyy kkk
    Output:
    3|hello:hello, ny:người yêu

    Input:
    4|heloooo nhaa :vvv
    Output:
    4|helo:hello, nhaa:nhé
     
    Input:
    5|vễ hưn
    Output:
    5|vễ hưn:dễ thương
    
    ⚠️ NHẮC LẠI: CHỈ OUTPUT THEO FORMAT TRÊN, KHÔNG CÓ GIẢI THÍCH HAY COMMENT GÌ THÊM!
    """),
    ("human", "{hard_chunks}")
])

# ==========================================
# HÀM BỔ TRỢ: DỌN RÁC CẢM XÚC
# ==========================================
def clean_social_media_noise(text):
    if not isinstance(text, str):
        return ""
    # Xóa icon cảm xúc (:), :))), =)), :v, xD, @@, ^^, T_T...)
    emoticon_pattern = r'([:=;][-~]?[)(DpvV3><]+|=[)]+|=[(]+|\^\^|@@|T_T|T\.T|<3|xD|:v|:\]|:\[)'
    text = re.sub(emoticon_pattern, ' ', text, flags=re.IGNORECASE)
    # Giảm dấu câu lặp lại (!!! -> !)
    text = re.sub(r'([!?,.]){2,}', r'\1', text)
    # Dọn khoảng trắng thừa
    return re.sub(r'\s+', ' ', text).strip()

# ==========================================
# CHẶNG 1: QUÉT LOCAL & LỌC TRÙNG (CPU)
# ==========================================
def first_pass_scan(df, original_col="original", normalized_col="gemini_normalized"):
    row_easy_pairs = {}
    row_hard_needs = {}
    unique_hard_chunks = set()

    print(f"🔍 [1/3] Đang dùng Python + Regex quét sạch rác và đối chiếu: {original_col} vs {normalized_col}...")
    for _, row in df.iterrows():
        row_id = str(row['id'])
        
        # Dọn rác
        clean_orig = clean_social_media_noise(row[original_col])
        clean_norm = clean_social_media_noise(row[normalized_col])
        
        orig_tokens = clean_orig.split()
        norm_tokens = clean_norm.split()
        
        matcher = difflib.SequenceMatcher(None, orig_tokens, norm_tokens)
        easy = []
        hard = []
        
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == 'replace':
                o_chunk = orig_tokens[i1:i2]
                n_chunk = norm_tokens[j1:j2]
                
                
                # Chốt luôn mapping 1 -> N (không cần AI)
                if len(o_chunk) == 1 and len(n_chunk) >= 1:
                    easy.append((o_chunk[0], " ".join(n_chunk)))
                else:
                    # Gộp cụm khó để AI xử lý
                    chunk_str = f"{' '.join(o_chunk)} -> {' '.join(n_chunk)}"
                    hard.append(chunk_str)
                    unique_hard_chunks.add(chunk_str)
                    
        row_easy_pairs[row_id] = easy
        row_hard_needs[row_id] = hard

    print(f"✅ Quét xong {len(df)} dòng. Phát hiện {len(unique_hard_chunks)} cụm khó DUY NHẤT.")
    return row_easy_pairs, row_hard_needs, list(unique_hard_chunks)

# ==========================================
# CHẶNG 2: GỌI LLM GIẢI MÃ CÓ CHECKPOINT
# ==========================================
def resolve_global_dictionary(unique_hard_chunks, model_name="gemini", llm_instance=None, dict_file=None):
    if dict_file is None:
        dict_file = f"hard_chunks_cache_{model_name}.json"
    
    print(f"\n🤖 [2/3] Khởi động AI ({model_name}) giải mã các cụm khó...")
    
    if llm_instance is None:
        print(f"   ❌ Lỗi: Model {model_name} không được cấu hình!")
        return {}
    
    global_dict = {}
    
    # Đọc Cache (chống sập)
    if os.path.exists(dict_file):
        try:
            with open(dict_file, "r", encoding="utf-8") as f:
                global_dict = json.load(f)
            print(f"   🔄 Đã khôi phục {len(global_dict)} cụm từ file cache JSON.")
        except Exception as e:
            print(f"   ⚠️ Lỗi đọc cache: {e}")

    # Lọc những cụm chưa làm
    remaining_chunks = [chunk for chunk in unique_hard_chunks if chunk not in global_dict]
    
    if not remaining_chunks:
        print("   ✅ Toàn bộ cụm khó đã có sẵn trong từ điển. Bỏ qua bước gọi API!")
        return {k: [tuple(pair) for pair in v] for k, v in global_dict.items()}

    print(f"   📡 Bắt đầu gọi API cho {len(remaining_chunks)} cụm còn lại...")
    batch_size = 25
    
    # Sử dụng prompt đã định nghĩa ở trên
    chain = prompt | llm_instance
    
    for i in range(0, len(remaining_chunks), batch_size):
        batch_chunks = remaining_chunks[i:i + batch_size]
        input_lines = [f"{idx}|{chunk}" for idx, chunk in enumerate(batch_chunks)]
        prompt_text = "\n".join(input_lines)
        
        try:
            res = chain.invoke({"hard_chunks": prompt_text})
            raw_text = res.content.replace("```text", "").replace("```", "").strip()
            
            for line in raw_text.split('\n'):
                line = line.strip()
                if not line or '|' not in line:
                    continue
                
                try:
                    parts = line.split('|', 1)
                    if len(parts) < 2:
                        continue
                        
                    idx_str = parts[0].strip()
                    pairs_str = parts[1].strip()
                    
                    # Kiểm tra idx có phải số không
                    if not idx_str.isdigit():
                        continue
                    
                    idx = int(idx_str)
                    
                    # Kiểm tra idx có nằm trong batch không
                    if idx < 0 or idx >= len(batch_chunks):
                        continue
                    
                    original_chunk_str = batch_chunks[idx]
                    resolved_pairs = []
                    
                    if pairs_str:
                        for p in pairs_str.split(','):
                            if ':' in p:
                                tc, std = p.split(':', 1)
                                resolved_pairs.append([tc.strip(), std.strip()]) 
                                
                    global_dict[original_chunk_str] = resolved_pairs
                    
                except (ValueError, IndexError) as parse_err:
                    # Bỏ qua dòng parse lỗi
                    continue
            
            # Lưu Cache tức thì
            with open(dict_file, "w", encoding="utf-8") as f:
                json.dump(global_dict, f, ensure_ascii=False, indent=2)
                
            print(f"   💾 Lưu nháp thành công. Xong {min(i + batch_size, len(remaining_chunks))}/{len(remaining_chunks)} cụm.")
            
        except Exception as e:
            print(f"   ⚠️ Lỗi API (Sẽ thử lại ở lần chạy sau): {e}")
            
        time.sleep(4) # Chống Rate Limit
        
    return {k: [tuple(pair) for pair in v] for k, v in global_dict.items()}

# ==========================================
# CHẶNG 3: MAP NGƯỢC ID VÀ LƯU CSV
# ==========================================
def ultimate_processor(input_csv, output_csv):
    try:
        df = pd.read_csv(input_csv)
    except FileNotFoundError:
        print(f"❌ Không tìm thấy file {input_csv}")
        return

    if df.empty:
        print("✅ File CSV rỗng!")
        return
    
    start_time = time.time()
    
    # Xác định các model cần xử lý (tự động phát hiện các cột *_normalized)
    models_config = []
    
    # Mapping model name -> LLM instance
    model_llm_map = {
        'gemini': llm_gemini,
        'qwen': llm_qwen,
        'qwen3_32b': llm_qwen,
    }
    
    # Duyệt tất cả columns, tìm những cái có 'normalized'
    for col in df.columns:
        if 'normalized' in col:
            # Trích tên model từ column name (vd: gemini_normalized -> gemini)
            model_name = col.replace('_normalized', '').strip()
            llm_instance = model_llm_map.get(model_name)
            
            if llm_instance:
                models_config.append({
                    'name': model_name,
                    'normalized_col': col,
                    'output_col': f'vocab-{model_name}',
                    'llm': llm_instance
                })
    
    if not models_config:
        print("❌ Không tìm thấy cột *_normalized nào hoặc LLM không được cấu hình!")
        return
    
    print(f"📋 Sẽ xử lý {len(models_config)} model: {', '.join([m['name'] for m in models_config])}")
    
    # Xử lý từng model riêng biệt
    all_vocab_results = {}
    
    for model_cfg in models_config:
        print(f"\n{'='*60}")
        print(f"🔄 ĐANG XỬ LÝ MODEL: {model_cfg['name'].upper()}")
        print(f"{'='*60}")
        
        # Bước 1: Quét local
        row_easy, row_hard, unique_hard = first_pass_scan(
            df, 
            original_col='original', 
            normalized_col=model_cfg['normalized_col']
        )
        
        # Bước 2: Gọi LLM
        global_resolved_dict = resolve_global_dictionary(
            unique_hard, 
            model_name=model_cfg['name'],
            llm_instance=model_cfg['llm']
        )
        
        # Bước 3: Lắp ráp kết quả
        print(f"\n🧩 [3/3] Đang lắp ráp kết quả cho {model_cfg['name']}...")
        vocab_results = []
        
        for _, row in df.iterrows():
            row_id = str(row['id'])
            
            # 1. Lấy đồ dễ
            pairs = row_easy.get(row_id, []).copy()
            
            # 2. Lấy đồ khó từ Từ Điển AI
            for hard_chunk in row_hard.get(row_id, []):
                resolved = global_resolved_dict.get(hard_chunk, [])
                pairs.extend(resolved)
            
            # 3. Lọc trùng các tuple trong mảng, giữ nguyên thứ tự xuất hiện
            unique_pairs = list(dict.fromkeys(pairs))

            vocab_results.append(str(unique_pairs))
        
        all_vocab_results[model_cfg['output_col']] = vocab_results
    
    # Ghi tất cả vocab columns vào DataFrame
    for col_name, values in all_vocab_results.items():
        df[col_name] = values
    
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"🎉 XUẤT SẮC! Hoàn thành toàn bộ {len(df)} dòng trong {elapsed:.2f} giây!")
    print(f"📁 Dữ liệu chuẩn 100% đã được lưu tại: {output_csv}")
    print(f"📊 Các cột vocab được tạo: {', '.join(all_vocab_results.keys())}")
    print(f"{'='*60}")

# ==========================================
# KHỞI CHẠY
# ==========================================
if __name__ == "__main__":
    INPUT_FILE = "data/human_checking/safe/threads_dataset.csv"
    OUTPUT_FILE = "data/cleaned/check_vocab/threads_dataset.csv"
    ultimate_processor(INPUT_FILE, OUTPUT_FILE)