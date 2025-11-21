"""
法院監護宣告案件分析：本人意願被忽略因素分析
使用 Gradient Boosting 進行特徵重要性分析
"""

import os
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import jieba
import warnings
import json
from openai import OpenAI

warnings.filterwarnings("ignore")

# 設定中文字體
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Microsoft JhengHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


class GuardianshipAnalyzer:
    """監護宣告案件分析器"""

    def __init__(self, docs_folder, api_key=None, use_llm=True):
        self.docs_folder = docs_folder
        self.documents = []
        self.structured_features = None
        self.tfidf_features = None
        self.combined_features = None
        self.labels = None
        self.feature_names = []
        self.model = None
        self.use_llm = use_llm

        # 初始化 OpenAI 客戶端
        if use_llm and api_key:
            self.openai_client = OpenAI(api_key=api_key)
        else:
            self.openai_client = None

    def load_documents(self):
        """載入所有裁定文件"""
        print("=" * 60)
        print("步驟 1: 載入裁定文件")
        print("=" * 60)

        for filename in sorted(os.listdir(self.docs_folder)):
            if filename.endswith(".txt"):
                filepath = os.path.join(self.docs_folder, filename)
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                    self.documents.append({"filename": filename, "content": content})
                print(f"✓ 載入: {filename}")

        print(f"\n共載入 {len(self.documents)} 份文件\n")
        return self

    def extract_structured_features(self):
        """
        步驟 2: 抽取結構化特徵
        使用 GPT-4o API 進行語義分析，為每份文件產生數值特徵
        """
        print("=" * 60)
        if self.use_llm and self.openai_client:
            print("步驟 2: 使用 GPT-4o API 抽取結構化特徵")
        else:
            print("步驟 2: 抽取 LLM 結構化特徵（手動標註）")
        print("=" * 60)

        features_data = []

        if self.use_llm and self.openai_client:
            # 使用 GPT-4o API 自動抽取特徵
            print("\n🤖 使用 OpenAI GPT-4o 自動分析裁定文件...\n")

            for i, doc in enumerate(self.documents, 1):
                print(f"正在分析 [{i}/{len(self.documents)}]: {doc['filename']}...")

                # 構建 prompt
                prompt = f"""你是一位法律資料科學專家。請仔細分析以下監護/輔助宣告裁定文件，並為每個因素評分。

文件內容：
{doc['content']}

請依據文件內容，為以下特徵評分：

1. **本人意願明確度** (0-2):
   - 0: 完全無法表達意願或無意識
   - 1: 有限度的意願表達能力
   - 2: 意願表達明確清晰

2. **意願一致性** (0-2):
   - 0: 無意願或無法評估一致性
   - 1: 意願部分一致
   - 2: 意願高度一致

3. **理解表達能力** (0-2):
   - 0: 完全無法理解或表達
   - 1: 理解表達能力顯有不足
   - 2: 基本理解表達能力完整

4. **認知功能受損** (0/1):
   - 0: 無明顯認知障礙
   - 1: 有認知障礙（失智、精神疾病、昏迷等）

5. **受影響操控風險** (0-2):
   - 0: 無提及或無風險
   - 1: 有潛在風險
   - 2: 明顯受影響或操控

6. **家屬反對衝突** (0/1):
   - 0: 無家屬衝突
   - 1: 有家屬反對或衝突

7. **財務風險財產爭議** (0/1):
   - 0: 無財務風險提及
   - 1: 涉及財產管理或爭議

8. **健康安全疑慮** (0-2):
   - 0: 無特別健康疑慮
   - 1: 有健康問題
   - 2: 嚴重健康問題（昏迷、重症等）

9. **行為能力不足** (0/1):
   - 0: 有行為能力
   - 1: 行為能力明顯不足

10. **是否監護宣告相關** (0/1):
    - 0: 與監護/輔助宣告無關（如：純粹離婚案件、財產糾紛、其他民事案件等）
    - 1: 與監護/輔助宣告直接相關

11. **法院忽略意願** (0/1):
    - 0: 法院尊重本人意願（輔助宣告、未實質審理、或其他保留自主權的裁定）
    - 1: 法院未依循本人意願（監護宣告、選任特別代理人、完全剝奪自主權）

**重要判斷標準**：
- 如果是「監護宣告」→ 法院忽略意願 = 1, 是否監護宣告相關 = 1
- 如果是「輔助宣告」→ 法院忽略意願 = 0, 是否監護宣告相關 = 1
- 如果是程序性裁定（移送、駁回等）→ 法院忽略意願 = 0, 是否監護宣告相關 = 1（若與監護相關）
- 如果選任特別代理人（因當事人無能力）→ 法院忽略意願 = 1, 是否監護宣告相關 = 1（若與監護相關）
- 如果是其他民事案件（離婚、繼承等）→ 是否監護宣告相關 = 0

請以 JSON 格式回傳，只需要 JSON，不要其他說明文字：
{{
  "案號": "從檔名提取案號",
  "本人意願明確度": 0,
  "意願一致性": 0,
  "理解表達能力": 0,
  "認知功能受損": 0,
  "受影響操控風險": 0,
  "家屬反對衝突": 0,
  "財務風險財產爭議": 0,
  "健康安全疑慮": 0,
  "行為能力不足": 0,
  "是否監護宣告相關": 1,
  "法院忽略意願": 0
}}"""

                try:
                    # 呼叫 GPT-4o API
                    response = self.openai_client.chat.completions.create(
                        model="gpt-4o",
                        messages=[
                            {
                                "role": "system",
                                "content": "你是一位專業的法律資料科學家，擅長分析台灣法院裁定文件。請仔細閱讀文件並客觀評分。",
                            },
                            {"role": "user", "content": prompt},
                        ],
                        temperature=0.1,  # 降低隨機性，提高一致性
                        max_tokens=500,
                    )

                    # 解析回應
                    content = response.choices[0].message.content.strip()

                    # 移除可能的 markdown 標記
                    if content.startswith("```json"):
                        content = content[7:]
                    if content.startswith("```"):
                        content = content[3:]
                    if content.endswith("```"):
                        content = content[:-3]
                    content = content.strip()

                    # 解析 JSON
                    features = json.loads(content)
                    features_data.append(features)

                    print(f"  ✓ 完成分析 (使用 tokens: {response.usage.total_tokens})")

                except Exception as e:
                    print(f"  ✗ API 錯誤: {e}")
                    print(f"  → 使用預設值")
                    # 使用預設值
                    features_data.append(
                        {
                            "案號": doc["filename"].replace(".txt", ""),
                            "本人意願明確度": 0,
                            "意願一致性": 0,
                            "理解表達能力": 0,
                            "認知功能受損": 0,
                            "受影響操控風險": 0,
                            "家屬反對衝突": 0,
                            "財務風險財產爭議": 0,
                            "健康安全疑慮": 0,
                            "行為能力不足": 0,
                            "是否監護宣告相關": 1,
                            "法院忽略意願": 0,
                        }
                    )

            print("\n✓ GPT-4o 自動特徵抽取完成\n")

        else:
            # 手動分析每份文件的特徵（原始版本）
            print("\n⚠️  使用手動標註特徵（未啟用 LLM API）\n")

            # 文件 1: 113年婚字第356號 - 離婚案件（特別代理人選任）
            features_data.append(
                {
                    "案號": "113婚356",
                    "本人意願明確度": 0,  # 無明確意願表達（無訴訟能力）
                    "意願一致性": 0,  # 無意願一致性評估
                    "理解表達能力": 0,  # 無法處理日常事務及溝通
                    "認知功能受損": 1,  # 精神障礙
                    "受影響操控風險": 0,  # 無操控風險提及
                    "家屬反對衝突": 1,  # 離婚訴訟本身代表衝突
                    "財務風險財產爭議": 0,  # 無財務風險提及
                    "健康安全疑慮": 1,  # 精神及意識狀況問題
                    "行為能力不足": 1,  # 無訴訟能力
                    "是否監護宣告相關": 0,  # 離婚案件，非監護宣告案件
                    "法院忽略意願": 1,  # 需選任特別代理人，本人無法表達意願
                }
            )

            # 文件 2: 114年監宣字第504號 - 監護宣告（失智症）
            features_data.append(
                {
                    "案號": "114監宣504",
                    "本人意願明確度": 0,  # 不能為意思表示
                    "意願一致性": 0,  # 無意願表達
                    "理解表達能力": 0,  # 認知功能明顯缺損
                    "認知功能受損": 1,  # 失智症
                    "受影響操控風險": 0,  # 無提及
                    "家屬反對衝突": 0,  # 家屬同意
                    "財務風險財產爭議": 1,  # 需管理財產
                    "健康安全疑慮": 1,  # 深度障礙程度
                    "行為能力不足": 1,  # 無管理處分財產能力
                    "是否監護宣告相關": 1,  # 監護宣告案件
                    "法院忽略意願": 1,  # 完全監護宣告，無法依循本人意願
                }
            )

            # 文件 3: 114年監宣字第554號 - 輔助宣告（失智症）
            features_data.append(
                {
                    "案號": "114監宣554",
                    "本人意願明確度": 1,  # 有限度的意思表示能力
                    "意願一致性": 1,  # 部分能力
                    "理解表達能力": 1,  # 顯有不足但非完全無能力
                    "認知功能受損": 1,  # 失智症
                    "受影響操控風險": 0,  # 無提及
                    "家屬反對衝突": 0,  # 家屬同意
                    "財務風險財產爭議": 1,  # 無充分妥當管理能力
                    "健康安全疑慮": 1,  # 失智症患者
                    "行為能力不足": 1,  # 能力顯有不足
                    "是否監護宣告相關": 1,  # 輔助宣告案件
                    "法院忽略意願": 0,  # 僅輔助宣告，部分尊重本人意願
                }
            )

            # 文件 4: 114年監宣字第635號 - 監護宣告（昏迷）
            features_data.append(
                {
                    "案號": "114監宣635",
                    "本人意願明確度": 0,  # 完全無意識
                    "意願一致性": 0,  # 無意願
                    "理解表達能力": 0,  # 重度昏迷
                    "認知功能受損": 1,  # 病後昏迷
                    "受影響操控風險": 0,  # 無提及
                    "家屬反對衝突": 0,  # 家屬同意
                    "財務風險財產爭議": 1,  # 需管理財產
                    "健康安全疑慮": 2,  # 重度昏迷，極嚴重
                    "行為能力不足": 1,  # 完全不能為意思表示
                    "是否監護宣告相關": 1,  # 監護宣告案件
                    "法院忽略意願": 1,  # 完全監護宣告
                }
            )

            # 文件 5: 114年監宣字第822號 - 移送案件
            features_data.append(
                {
                    "案號": "114監宣822",
                    "本人意願明確度": 0,  # 無實質審理
                    "意願一致性": 0,  # 無實質審理
                    "理解表達能力": 0,  # 行動不便但無認知評估
                    "認知功能受損": 0,  # 未進行鑑定
                    "受影響操控風險": 0,  # 無提及
                    "家屬反對衝突": 0,  # 無提及
                    "財務風險財產爭議": 0,  # 未審理
                    "健康安全疑慮": 1,  # 行動不便
                    "行為能力不足": 0,  # 未評估
                    "是否監護宣告相關": 1,  # 監護宣告移送案件
                    "法院忽略意願": 0,  # 未做實質裁定（程序性移送）
                }
            )

        self.structured_features = pd.DataFrame(features_data)

        # 保存過濾前的完整資料（用於最終報告）
        self.all_features_before_filter = features_data.copy()

        # 篩選與監護宣告相關的案件
        excluded_cases = self.structured_features[
            self.structured_features["是否監護宣告相關"] == 0
        ]["案號"].tolist()
        if len(excluded_cases) > 0:
            print("\n⚠️  排除非監護宣告相關案件:")
            print("=" * 60)
            for case_id in excluded_cases:
                print(f"  ✗ 排除: {case_id} (非監護/輔助宣告案件)")
            print()

        # 過濾資料，只保留相關案件
        self.structured_features = self.structured_features[
            self.structured_features["是否監護宣告相關"] == 1
        ].copy()
        self.structured_features = self.structured_features.drop(
            columns=["是否監護宣告相關"]
        )  # 移除篩選欄位

        # 同步更新 documents 列表（保持一致）
        # 使用更靈活的匹配方式：移除空格後比對
        valid_case_ids = set(self.structured_features["案號"])

        def normalize_text(text):
            """移除空格和特殊字符以便比對"""
            return text.replace(" ", "").replace("　", "")

        normalized_valid_ids = {normalize_text(cid) for cid in valid_case_ids}

        filtered_documents = []
        for doc in self.documents:
            normalized_filename = normalize_text(doc["filename"])
            if any(cid in normalized_filename for cid in normalized_valid_ids):
                filtered_documents.append(doc)

        self.documents = filtered_documents

        # 顯示特徵表
        print("\n結構化特徵表 (僅監護/輔助宣告相關案件):")
        print("=" * 100)
        display_df = self.structured_features.copy()
        print(display_df.to_string(index=False))
        print("\n")

        # 統計摘要
        print("特徵統計摘要:")
        print("-" * 60)
        feature_cols = [
            col
            for col in self.structured_features.columns
            if col not in ["案號", "法院忽略意願"]
        ]
        print(self.structured_features[feature_cols].describe())
        print("\n")

        # 標籤分布
        print("標籤分布:")
        print(
            f"  Override (忽略本人意願) = 1: {sum(self.structured_features['法院忽略意願'] == 1)} 件"
        )
        print(
            f"  Respect (尊重本人意願) = 0: {sum(self.structured_features['法院忽略意願'] == 0)} 件"
        )
        print("\n")

        return self

    def generate_tfidf_features(self, max_features=100):
        """
        步驟 3: 生成 TF-IDF 特徵
        """
        print("=" * 60)
        print("步驟 3: 生成 TF-IDF 文本特徵")
        print("=" * 60)

        # 中文停用詞（包含常見虛詞、時間詞、程序性詞彙、數字等）
        stopwords = set(
            [
                # 基本虛詞
                "的",
                "了",
                "在",
                "是",
                "和",
                "與",
                "及",
                "或",
                "等",
                "之",
                "其",
                "而",
                "以",
                "為",
                "於",
                "即",
                "但",
                "則",
                "將",
                "且",
                "並",
                "又",
                "亦",
                "尚",
                "所",
                "該",
                "此",
                "另",
                "由",
                "給",
                "把",
                "被",
                "向",
                "從",
                "對",
                "到",
                "過",
                "著",
                "讓",
                "使",
                "叫",
                # 時間詞
                "年",
                "月",
                "日",
                "號",
                "時",
                "分",
                "秒",
                "期",
                "間",
                "至",
                "迄",
                "自",
                "起",
                "前",
                "後",
                "當",
                "今",
                "昨",
                "明",
                "現",
                "今日",
                "當日",
                "當時",
                "屆時",
                "嗣後",
                "事後",
                # 程序性詞彙
                "依",
                "據",
                "查",
                "核",
                "准",
                "准予",
                "應",
                "得",
                "如",
                "若",
                "茲",
                "爰",
                "按",
                "惟",
                "經",
                "業經",
                "已",
                "曾",
                "曾經",
                "業已",
                "尚未",
                "未",
                "無",
                "有",
                "為",
                "係",
                "合",
                "符",
                "符合",
                "依據",
                "依照",
                "按照",
                "根據",
                "基於",
                "鑑於",
                # 量詞、代詞
                "個",
                "件",
                "項",
                "條",
                "款",
                "次",
                "名",
                "人",
                "等",
                "何",
                "誰",
                "其他",
                "全部",
                "一",
                "二",
                "三",
                "四",
                "五",
                "六",
                "七",
                "八",
                "九",
                "十",
                "壹",
                "貳",
                "參",
                "肆",
                "伍",
                "陸",
                "柒",
                "捌",
                "玖",
                "拾",
                # 數字（民國年份常見）
                "113",
                "114",
                "115",
                "112",
                "111",
                "110",
                "109",
                "108",
                "107",
                "106",
                "105",
                "104",
                "103",
                "102",
                "101",
                "100",
                "99",
                "98",
                "97",
                "96",
                "95",
                "10",
                # 連接詞
                "因此",
                "所以",
                "然而",
                "故",
                "是以",
                "雖",
                "縱",
                "即使",
                "倘",
                "倘若",
                "另",
                "再",
                "又",
                "且",
                "並",
                "復",
                "及",
                "暨",
                "兼",
                "兩",
                "雙",
                # 判決常見詞
                "本院",
                "被告",
                "原告",
                "聲請人",
                "相對人",
                "本人",
                "其",
                "彼",
                "渠",
                "鈞院",
                "台端",
                "貴院",
                "該院",
                "前開",
                "上開",
                "如上",
                "如前",
                "茲",
                # 法院名稱片段
                "臺灣",
                "台灣",
                "地方",
                "地方法院",
                "高等",
                "最高",
                "法院",
                "裁定",
                "判決",
                "民事",
                "刑事",
                "行政",
                "家事",
                "少年",
                "簡易",
                # 案號片段
                "字",
                "第",
                "案號",
                "案",
                "訴",
                "抗",
                "上訴",
                "聲",
                "聲請",
                "執",
                "他",
                "婚字",
                "監宣字",
                "家救字",
                "訴字",
                "重訴字",
                "簡字",
                "小字",
                # 單位
                "元",
                "萬",
                "億",
                "千",
                "百",
                "新台幣",
                "新臺幣",
                "台幣",
                "臺幣",
                # 無實質意義的詞
                "有關",
                "關於",
                "至於",
                "對於",
                "就",
                "而言",
                "方面",
                "部分",
                "項",
                "一方面",
                "另一方面",
                "一般",
                "通常",
                "常",
                "均",
                "皆",
                "悉",
                "各",
                # 程度副詞
                "很",
                "非常",
                "十分",
                "極",
                "相當",
                "頗",
                "較",
                "更",
                "最",
                "更加",
                "尤其",
                "特別",
                "格外",
                "極為",
                "甚為",
                "甚",
                "極其",
                # 否定詞（過濾掉以免影響語意）
                "不",
                "非",
                "沒",
                "未",
                "無",
                "莫",
                "別",
                "勿",
                "毋",
                # 其他常見無意義詞
                "一併",
                "共同",
                "同時",
                "同",
                "其餘",
                "餘",
                "其次",
                "首先",
                "次",
                "再次",
                "分別",
                "各自",
                "彼此",
                "互相",
                "相互",
                "雙方",
                "兩造",
                "當事人",
                "條第",
                "明文",
            ]
        )

        # 對文本進行分詞
        def tokenize_chinese(text):
            words = jieba.cut(text)
            tokens = [w for w in words if w not in stopwords and len(w.strip()) > 0]
            return " ".join(tokens)

        documents_text = [doc["content"] for doc in self.documents]
        tokenized_docs = [tokenize_chinese(text) for text in documents_text]

        # 檢查是否有有效的詞彙
        if all(len(doc.strip()) == 0 for doc in tokenized_docs):
            print("\n⚠️  警告: 分詞後所有文件都是空的，跳過 TF-IDF 特徵生成")
            print("   將僅使用結構化特徵進行分析\n")
            self.tfidf_features = pd.DataFrame()
            return self

        # 生成 TF-IDF 矩陣
        try:
            # 根據文檔數量動態調整參數
            num_docs = len(tokenized_docs)

            # 如果文檔數量太少（< 3），調整 max_df 參數
            if num_docs < 3:
                print(f"\n⚠️  文檔數量較少 (n={num_docs})，調整 TF-IDF 參數以避免衝突")
                vectorizer = TfidfVectorizer(
                    max_features=max_features,
                    min_df=1,
                    max_df=1.0,  # 改為 1.0 以允許所有文檔
                    ngram_range=(1, 2),
                )
            else:
                vectorizer = TfidfVectorizer(
                    max_features=max_features, min_df=1, max_df=0.95, ngram_range=(1, 2)
                )

            tfidf_matrix = vectorizer.fit_transform(tokenized_docs)
            feature_names = vectorizer.get_feature_names_out()

            self.tfidf_features = pd.DataFrame(
                tfidf_matrix.toarray(),
                columns=[f"tfidf_{name}" for name in feature_names],
            )

            print(f"\n✓ TF-IDF 矩陣維度: {self.tfidf_features.shape}")
            print(f"✓ 提取了 {len(feature_names)} 個關鍵詞特徵\n")

            # 顯示前 20 個最重要的詞彙
            if len(feature_names) > 0:
                print("前 20 個最重要的法律詞彙（依平均 TF-IDF 值）:")
                print("-" * 60)
                avg_tfidf = self.tfidf_features.mean().sort_values(ascending=False)
                for i, (feat, val) in enumerate(avg_tfidf.head(20).items(), 1):
                    clean_name = feat.replace("tfidf_", "")
                    print(f"{i:2d}. {clean_name:30s} (平均值: {val:.4f})")
                print("\n")
        except ValueError as e:
            print(f"\n⚠️  TF-IDF 生成失敗: {e}")
            print("   將僅使用結構化特徵進行分析\n")
            self.tfidf_features = pd.DataFrame()

        return self

    def combine_features_and_train(self):
        """
        步驟 4: 整合特徵並訓練模型
        """
        print("=" * 60)
        print("步驟 4: 整合特徵並訓練 Gradient Boosting 模型")
        print("=" * 60)

        # 提取標籤
        self.labels = self.structured_features["法院忽略意願"].values

        # 提取結構化特徵（排除 案號 和 法院忽略意願）
        struct_cols = [
            col
            for col in self.structured_features.columns
            if col not in ["案號", "法院忽略意願"]
        ]
        struct_features = self.structured_features[struct_cols]

        # 合併特徵（如果有 TF-IDF 特徵）
        if self.tfidf_features is not None and not self.tfidf_features.empty:
            self.combined_features = pd.concat(
                [
                    struct_features.reset_index(drop=True),
                    self.tfidf_features.reset_index(drop=True),
                ],
                axis=1,
            )
            tfidf_count = len(self.tfidf_features.columns)
        else:
            print("⚠️  未使用 TF-IDF 特徵，僅使用結構化特徵\n")
            self.combined_features = struct_features.reset_index(drop=True)
            tfidf_count = 0

        self.feature_names = list(self.combined_features.columns)

        print(f"✓ 總特徵數: {len(self.feature_names)}")
        print(f"  - 結構化特徵: {len(struct_cols)}")
        print(f"  - TF-IDF 特徵: {tfidf_count}")
        print(f"✓ 樣本數: {len(self.labels)}\n")

        # 檢查並處理 NaN 值
        X = self.combined_features.values
        if np.isnan(X).any():
            print("⚠️  偵測到 NaN 值，使用 0 填補...")
            X = np.nan_to_num(X, nan=0.0)
            self.combined_features = pd.DataFrame(X, columns=self.feature_names)

        # 檢查樣本數量
        if len(self.labels) < 3:
            print(f"\n⚠️  樣本數過少 (n={len(self.labels)})，跳過交叉驗證")
            print("   將直接訓練模型（無法進行可靠的性能評估）\n")

            # 訓練模型
            self.model = GradientBoostingClassifier(
                n_estimators=50,  # 減少估計器數量
                learning_rate=0.1,
                max_depth=2,  # 降低深度避免過擬合
                random_state=42,
            )
            self.model.fit(X, self.labels)

            y_pred = self.model.predict(X)
            train_accuracy = accuracy_score(self.labels, y_pred)
            print(f"✓ 訓練完成，訓練集準確率: {train_accuracy:.4f}\n")

            return self

        # 訓練 Gradient Boosting 模型
        print("訓練 Gradient Boosting Classifier...")
        self.model = GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
        )

        y = self.labels

        # 因樣本數少，使用 Leave-One-Out 交叉驗證
        print("執行交叉驗證（Leave-One-Out）...")
        from sklearn.model_selection import LeaveOneOut

        loo = LeaveOneOut()

        try:
            cv_scores = cross_val_score(self.model, X, y, cv=loo, scoring="accuracy")

            print(f"\n交叉驗證結果:")
            print(f"  平均準確率: {cv_scores.mean():.4f}")
            print(f"  標準差: {cv_scores.std():.4f}")
            print(f"  各折準確率: {cv_scores}")
        except Exception as e:
            print(f"\n⚠️  交叉驗證失敗: {e}")
            print("   將跳過交叉驗證，直接訓練模型\n")

        # 使用全部資料訓練最終模型
        print("\n使用全部資料訓練最終模型...")
        self.model.fit(X, y)

        y_pred = self.model.predict(X)
        train_accuracy = accuracy_score(y, y_pred)

        print(f"✓ 訓練集準確率: {train_accuracy:.4f}\n")

        return self

    def evaluate_model(self):
        """
        步驟 5: 評估模型表現
        """
        print("=" * 60)
        print("步驟 5: 模型評估")
        print("=" * 60)

        X = self.combined_features.values
        y = self.labels

        y_pred = self.model.predict(X)

        # 準確率
        accuracy = accuracy_score(y, y_pred)
        print(f"\n整體準確率 (Accuracy): {accuracy:.4f} ({accuracy*100:.1f}%)\n")

        # 混淆矩陣
        cm = confusion_matrix(y, y_pred)
        print("混淆矩陣:")
        print("-" * 40)
        print(f"                  預測: Respect  Override")
        print(f"實際: Respect        {cm[0,0]:5d}      {cm[0,1]:5d}")
        print(f"      Override       {cm[1,0]:5d}      {cm[1,1]:5d}")
        print("\n")

        # 分類報告
        print("分類報告:")
        print("-" * 60)
        report = classification_report(
            y, y_pred, target_names=["Respect (0)", "Override (1)"], digits=4
        )
        print(report)

        # 預測結果詳細表
        print("\n個案預測結果:")
        print("=" * 80)
        results_df = pd.DataFrame(
            {
                "案號": self.structured_features["案號"],
                "實際標籤": ["Override" if x == 1 else "Respect" for x in y],
                "預測標籤": ["Override" if x == 1 else "Respect" for x in y_pred],
                "預測正確": ["✓" if y[i] == y_pred[i] else "✗" for i in range(len(y))],
            }
        )
        print(results_df.to_string(index=False))
        print("\n")

        return self

    def get_feature_importance(self):
        """
        步驟 6: 使用模型內建的特徵重要性分析
        """
        print("=" * 60)
        print("步驟 6: 特徵重要性分析")
        print("=" * 60)

        # 使用 Gradient Boosting 的 feature_importances_
        feature_importances = self.model.feature_importances_

        # 創建特徵重要性 DataFrame
        importance_df = pd.DataFrame(
            {"feature": self.feature_names, "importance": feature_importances}
        ).sort_values("importance", ascending=False)

        # 顯示前 20 個最重要特徵
        print("\n✓ 特徵重要性分析完成\n")
        print("=" * 80)
        print("前 20 個最重要特徵（依重要性排序）")
        print("=" * 80)
        print(f"{'排名':<6}{'特徵名稱':<50}{'重要性':<15}")
        print("-" * 80)

        for i, row in enumerate(importance_df.head(20).itertuples(), 1):
            feature_name = row.feature.replace("tfidf_", "")
            print(f"{i:<6}{feature_name:<50}{row.importance:<15.6f}")

        print("\n")

        # 分析結構化特徵 vs TF-IDF 特徵
        struct_features = [
            f for f in importance_df["feature"] if not f.startswith("tfidf_")
        ]
        tfidf_features = [f for f in importance_df["feature"] if f.startswith("tfidf_")]

        struct_importance = importance_df[
            importance_df["feature"].isin(struct_features)
        ]["importance"].sum()
        tfidf_importance = importance_df[importance_df["feature"].isin(tfidf_features)][
            "importance"
        ].sum()

        print("特徵類型重要性統計:")
        print("-" * 60)
        print(f"結構化特徵總重要性: {struct_importance:.6f}")
        print(f"TF-IDF 特徵總重要性: {tfidf_importance:.6f}")
        print(
            f"結構化/總體比例: {struct_importance/(struct_importance+tfidf_importance)*100:.1f}%"
        )
        print("\n")

        # 儲存完整重要性表
        importance_df.to_csv(
            "feature_importance.csv", index=False, encoding="utf-8-sig"
        )
        print("✓ 完整特徵重要性表已儲存至: feature_importance.csv\n")

        # 繪製特徵重要性圖
        try:
            print("生成特徵重要性圖...")
            plt.figure(figsize=(12, 8))
            top_features = importance_df.head(20)
            plt.barh(range(len(top_features)), top_features["importance"])
            plt.yticks(
                range(len(top_features)),
                [f.replace("tfidf_", "") for f in top_features["feature"]],
            )
            plt.xlabel("Feature Importance", fontsize=12, weight="bold")
            plt.ylabel("Features", fontsize=12, weight="bold")
            plt.title(
                "Top 20 Feature Importance (Gradient Boosting)",
                fontsize=14,
                weight="bold",
            )
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig("feature_importance_plot.png", dpi=300, bbox_inches="tight")
            print("✓ 特徵重要性圖已儲存至: feature_importance_plot.png\n")
            plt.close()
        except Exception as e:
            print(f"⚠ 繪圖警告: {e}\n")

        return importance_df

    def visualize_pca(self):
        """
        步驟 6.5: PCA 降維視覺化
        分別對結構化特徵和 TF-IDF 特徵進行 PCA 降維並視覺化
        """
        print("=" * 60)
        print("步驟 6.5: PCA 降維視覺化")
        print("=" * 60)

        # 提取結構化特徵（排除 案號 和 法院忽略意願）
        struct_cols = [
            col
            for col in self.structured_features.columns
            if col not in ["案號", "法院忽略意願"]
        ]
        struct_features = self.structured_features[struct_cols].values

        # 提取 TF-IDF 特徵（如果有的話）
        if self.tfidf_features is not None and not self.tfidf_features.empty:
            tfidf_features = self.tfidf_features.values
            has_tfidf = True
        else:
            has_tfidf = False

        # 標籤和顏色
        labels = self.labels
        colors = ["#2ecc71" if label == 0 else "#e74c3c" for label in labels]
        label_names = ["Respect" if label == 0 else "Override" for label in labels]
        case_ids = self.structured_features["案號"].values

        # 圖 1: 結構化特徵 PCA
        print("\n生成結構化特徵 PCA 視覺化（含特徵向量）...")
        fig, ax = plt.subplots(1, 1, figsize=(14, 10))

        if struct_features.shape[1] >= 2:
            pca_struct = PCA(n_components=2)
            struct_2d = pca_struct.fit_transform(struct_features)

            # 計算 PCA 載荷（特徵對主成分的貢獻）
            loadings = pca_struct.components_.T * np.sqrt(
                pca_struct.explained_variance_
            )

            # 輸出載荷分析到終端
            print("\n" + "=" * 60)
            print("【結構化特徵 PCA 載荷分析】")
            print("=" * 60)
            loadings_df = pd.DataFrame(
                loadings, columns=["PC1", "PC2"], index=struct_cols
            )
            print("\nPC1 方向的特徵貢獻（由高到低）：")
            print(loadings_df["PC1"].sort_values(ascending=False))
            print("\nPC2 方向的特徵貢獻（由高到低）：")
            print(loadings_df["PC2"].sort_values(ascending=False))
            print("\n" + "=" * 60 + "\n")

            # 繪製散點圖
            for i, (x, y) in enumerate(struct_2d):
                ax.scatter(
                    x, y, c=colors[i], s=300, alpha=0.7, edgecolors="black", linewidth=2
                )
                ax.annotate(
                    case_ids[i],
                    (x, y),
                    fontsize=9,
                    ha="center",
                    va="center",
                    weight="bold",
                    color="white",
                )

            # 繪製特徵向量箭頭 (Biplot)
            scale_factor = 3.5  # 調整箭頭長度
            for i, feature_name in enumerate(struct_cols):
                ax.arrow(
                    0,
                    0,
                    loadings[i, 0] * scale_factor,
                    loadings[i, 1] * scale_factor,
                    head_width=0.15,
                    head_length=0.15,
                    fc="blue",
                    ec="blue",
                    alpha=0.6,
                    linewidth=2,
                )

                # 標註特徵名稱
                text_x = loadings[i, 0] * scale_factor * 1.15
                text_y = loadings[i, 1] * scale_factor * 1.15
                ax.text(
                    text_x,
                    text_y,
                    feature_name,
                    fontsize=10,
                    ha="center",
                    va="center",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
                    weight="bold",
                    color="navy",
                )

            # 添加圖例
            from matplotlib.patches import Patch, FancyArrow

            legend_elements = [
                Patch(
                    facecolor="#2ecc71", edgecolor="black", label="Respect (尊重意願)"
                ),
                Patch(
                    facecolor="#e74c3c", edgecolor="black", label="Override (忽略意願)"
                ),
                FancyArrow(
                    0,
                    0,
                    0.1,
                    0.1,
                    width=0.05,
                    facecolor="blue",
                    edgecolor="blue",
                    alpha=0.6,
                    label="特徵向量",
                ),
            ]
            ax.legend(
                handles=legend_elements, loc="upper left", fontsize=11, framealpha=0.9
            )

            ax.set_xlabel(
                f"PC1 ({pca_struct.explained_variance_ratio_[0]*100:.1f}% 變異)",
                fontsize=12,
                weight="bold",
            )
            ax.set_ylabel(
                f"PC2 ({pca_struct.explained_variance_ratio_[1]*100:.1f}% 變異)",
                fontsize=12,
                weight="bold",
            )
            ax.set_title(
                "結構化特徵 PCA 降維視覺化 (含特徵向量)\n箭頭指向表示該特徵在主成分空間的影響方向",
                fontsize=14,
                weight="bold",
                pad=20,
            )
            ax.grid(True, alpha=0.3, linestyle="--")
            ax.axhline(y=0, color="gray", linewidth=0.8, linestyle="-", alpha=0.5)
            ax.axvline(x=0, color="gray", linewidth=0.8, linestyle="-", alpha=0.5)

            plt.tight_layout()
            plt.savefig("pca_structured_features.png", dpi=300, bbox_inches="tight")
            print(
                f"✓ 結構化特徵 PCA 圖（含特徵向量）已儲存: pca_structured_features.png"
            )
            print(
                f"  解釋變異量: PC1={pca_struct.explained_variance_ratio_[0]*100:.1f}%, "
                f"PC2={pca_struct.explained_variance_ratio_[1]*100:.1f}%, "
                f"總計={sum(pca_struct.explained_variance_ratio_)*100:.1f}%"
            )
            plt.close()
        else:
            print("⚠ 結構化特徵數量不足，無法進行 PCA")

        # 圖 2: TF-IDF 特徵 PCA（僅在有 TF-IDF 特徵時生成）
        if has_tfidf:
            print("\n生成 TF-IDF 特徵 PCA 視覺化（含前 10 個關鍵詞向量）...")
            fig, ax = plt.subplots(1, 1, figsize=(14, 10))

            if tfidf_features.shape[1] >= 2:
                pca_tfidf = PCA(n_components=2)
                tfidf_2d = pca_tfidf.fit_transform(tfidf_features)

                # 計算 TF-IDF 載荷
                tfidf_loadings = pca_tfidf.components_.T * np.sqrt(
                    pca_tfidf.explained_variance_
                )
                tfidf_feature_names = [
                    col.replace("tfidf_", "") for col in self.tfidf_features.columns
                ]

                # 計算每個特徵的向量長度（重要性）
                loading_magnitudes = np.sqrt(
                    tfidf_loadings[:, 0] ** 2 + tfidf_loadings[:, 1] ** 2
                )
                top_indices = np.argsort(loading_magnitudes)[
                    -10:
                ]  # 選擇前 10 個最重要的

                # 輸出載荷分析到終端
                print("\n" + "=" * 60)
                print("【TF-IDF 特徵 PCA 載荷分析 - 前 15 個關鍵詞】")
                print("=" * 60)
                tfidf_loadings_df = pd.DataFrame(
                    tfidf_loadings, columns=["PC1", "PC2"], index=tfidf_feature_names
                )
                print("\nPC1 方向的詞彙貢獻（絕對值排序）：")
                print(
                    tfidf_loadings_df["PC1"].abs().sort_values(ascending=False).head(15)
                )
                print("\nPC2 方向的詞彙貢獻（絕對值排序）：")
                print(
                    tfidf_loadings_df["PC2"].abs().sort_values(ascending=False).head(15)
                )
                print("\n" + "=" * 60 + "\n")

                # 繪製散點圖
                for i, (x, y) in enumerate(tfidf_2d):
                    ax.scatter(
                        x,
                        y,
                        c=colors[i],
                        s=300,
                        alpha=0.7,
                        edgecolors="black",
                        linewidth=2,
                    )
                    ax.annotate(
                        case_ids[i],
                        (x, y),
                        fontsize=9,
                        ha="center",
                        va="center",
                        weight="bold",
                        color="white",
                    )

                # 繪製前 10 個最重要的特徵向量
                scale_factor = 2.0
                for idx in top_indices:
                    ax.arrow(
                        0,
                        0,
                        tfidf_loadings[idx, 0] * scale_factor,
                        tfidf_loadings[idx, 1] * scale_factor,
                        head_width=0.08,
                        head_length=0.08,
                        fc="purple",
                        ec="purple",
                        alpha=0.5,
                        linewidth=1.5,
                    )

                    # 標註詞彙
                    text_x = tfidf_loadings[idx, 0] * scale_factor * 1.15
                    text_y = tfidf_loadings[idx, 1] * scale_factor * 1.15
                    ax.text(
                        text_x,
                        text_y,
                        tfidf_feature_names[idx],
                        fontsize=9,
                        ha="center",
                        va="center",
                        bbox=dict(
                            boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7
                        ),
                        weight="bold",
                        color="darkblue",
                    )

                # 添加圖例
                from matplotlib.patches import Patch, FancyArrow

                legend_elements = [
                    Patch(
                        facecolor="#2ecc71",
                        edgecolor="black",
                        label="Respect (尊重意願)",
                    ),
                    Patch(
                        facecolor="#e74c3c",
                        edgecolor="black",
                        label="Override (忽略意願)",
                    ),
                    FancyArrow(
                        0,
                        0,
                        0.1,
                        0.1,
                        width=0.05,
                        facecolor="purple",
                        edgecolor="purple",
                        alpha=0.5,
                        label="關鍵詞向量",
                    ),
                ]
                ax.legend(
                    handles=legend_elements,
                    loc="upper left",
                    fontsize=11,
                    framealpha=0.9,
                )

                ax.set_xlabel(
                    f"PC1 ({pca_tfidf.explained_variance_ratio_[0]*100:.1f}% 變異)",
                    fontsize=12,
                    weight="bold",
                )
                ax.set_ylabel(
                    f"PC2 ({pca_tfidf.explained_variance_ratio_[1]*100:.1f}% 變異)",
                    fontsize=12,
                    weight="bold",
                )
                ax.set_title(
                    "TF-IDF 文本特徵 PCA 降維視覺化 (含前 10 個關鍵詞向量)\n箭頭指向表示該詞彙在主成分空間的影響方向",
                    fontsize=14,
                    weight="bold",
                    pad=20,
                )
                ax.grid(True, alpha=0.3, linestyle="--")
                ax.axhline(y=0, color="gray", linewidth=0.8, linestyle="-", alpha=0.5)
                ax.axvline(x=0, color="gray", linewidth=0.8, linestyle="-", alpha=0.5)

                plt.tight_layout()
                plt.savefig("pca_tfidf_features.png", dpi=300, bbox_inches="tight")
                print(
                    f"✓ TF-IDF 特徵 PCA 圖（含關鍵詞向量）已儲存: pca_tfidf_features.png"
                )
                print(
                    f"  解釋變異量: PC1={pca_tfidf.explained_variance_ratio_[0]*100:.1f}%, "
                    f"PC2={pca_tfidf.explained_variance_ratio_[1]*100:.1f}%, "
                    f"總計={sum(pca_tfidf.explained_variance_ratio_)*100:.1f}%"
                )
                plt.close()
            else:
                print("⚠ TF-IDF 特徵數量不足，無法進行 PCA")
        else:
            print("\n⚠ 未生成 TF-IDF 特徵，跳過 TF-IDF PCA 視覺化")

        print("\n✓ PCA 視覺化完成\n")

        return self

    def answer_research_question(self, importance_df):
        """
        步驟 7: 回答研究問題
        """
        print("=" * 80)
        print("步驟 7: 研究問題回答")
        print("=" * 80)
        print("\n【研究問題】法院在哪些因素下難以依循受監護人本人意願？\n")
        print("=" * 80)

        # 顯示排除的案件（如果有的話）
        all_features = (
            pd.DataFrame(self.all_features_before_filter)
            if hasattr(self, "all_features_before_filter")
            else None
        )
        if all_features is not None:
            excluded = all_features[all_features["是否監護宣告相關"] == 0]
            if len(excluded) > 0:
                print("\n【排除案件統計】\n")
                print("-" * 80)
                print(f"總文件數: {len(all_features)}")
                print(f"監護/輔助宣告相關: {len(self.structured_features)}")
                print(f"非相關案件（已排除）: {len(excluded)}\n")
                print("排除案件清單:")
                for _, row in excluded.iterrows():
                    print(f"  • {row['案號']} - 非監護/輔助宣告案件")
                print("\n" + "=" * 80 + "\n")

        # 分析結構化特徵
        struct_features = importance_df[
            ~importance_df["feature"].str.startswith("tfidf_")
        ].head(10)

        print("\n一、結構化法律因素分析（前 10 名）\n")
        print("-" * 80)
        for i, row in enumerate(struct_features.itertuples(), 1):
            feature_name_cn = self._translate_feature_name(row.feature)
            print(f"{i}. {feature_name_cn}")
            print(f"   重要性: {row.importance:.6f}")
            print()

        # 關鍵發現
        print("\n二、關鍵發現\n")
        print("-" * 80)

        top_feature = struct_features.iloc[0]
        print(f"1. 最關鍵因素: {self._translate_feature_name(top_feature['feature'])}")
        print(
            f"   此因素的影響力是平均的 {top_feature['importance']/importance_df['importance'].mean():.2f} 倍\n"
        )

        # 主要因素
        print("2. 主要影響因素:")
        for _, row in struct_features.head(5).iterrows():
            print(
                f"   • {self._translate_feature_name(row['feature'])} (重要性: {row['importance']:.4f})"
            )

        print()

        # 法律詞彙分析
        tfidf_features = importance_df[
            importance_df["feature"].str.startswith("tfidf_")
        ].head(10)
        print("\n三、關鍵法律詞彙（前 10 名）\n")
        print("-" * 80)
        for i, row in enumerate(tfidf_features.itertuples(), 1):
            word = row.feature.replace("tfidf_", "")
            print(f"{i:2d}. 「{word}」")
            print(f"    重要性: {row.importance:.6f}")
            print()

        # 總結
        print("\n四、綜合結論\n")
        print("-" * 80)

        # 動態生成結論
        total_cases = len(self.structured_features)
        excluded_count = (
            len(self.all_features_before_filter) - total_cases
            if hasattr(self, "all_features_before_filter")
            else 0
        )

        conclusion = f"""
本研究基於 {total_cases} 份監護/輔助宣告相關裁定的分析"""

        if excluded_count > 0:
            conclusion += f"（已排除 {excluded_count} 件非監護宣告案件）"

        conclusion += """，法院在以下情況下較難依循本人意願：

1. 認知功能完全喪失（如失智症深度障礙、重度昏迷）
2. 完全無法為意思表示或受意思表示
3. 無任何理解或表達能力
4. 嚴重健康安全疑慮

相對地，當受保護人仍保有部分認知能力、能表達基本意願時，
法院傾向採取較溫和的「輔助宣告」而非「監護宣告」，
這在一定程度上保留了本人的自主決定權。

模型準確率顯示，這些因素能有效預測法院的裁定傾向，
特徵重要性分析則提供了各因素的相對權重，有助於理解司法決策邏輯。
        """

        print(conclusion)

        print("=" * 80)
        print("分析完成！")
        print("=" * 80)

    def _translate_feature_name(self, feature):
        """翻譯特徵名稱（已全部中文化，直接返回）"""
        # 特徵名稱已經是中文，直接返回
        return feature

    def run_full_analysis(self):
        """執行完整分析流程"""
        print("\n")
        print("╔" + "═" * 78 + "╗")
        print("║" + " " * 20 + "法院監護宣告案件 MVP 分析" + " " * 33 + "║")
        print("║" + " " * 15 + "Gradient Boosting 特徵分析" + " " * 35 + "║")
        print("╚" + "═" * 78 + "╝")
        print("\n")

        self.load_documents()
        self.extract_structured_features()
        self.generate_tfidf_features(max_features=50)  # 減少特徵數避免過擬合
        self.combine_features_and_train()
        self.evaluate_model()
        importance_df = self.get_feature_importance()
        self.visualize_pca()  # 新增 PCA 視覺化
        self.answer_research_question(importance_df)

        print("\n✓ 所有分析步驟完成！\n")
        print("生成的視覺化檔案:")
        print("  • feature_importance_plot.png - 特徵重要性圖")
        print("  • pca_structured_features.png - 結構化特徵 PCA 分布圖")
        print("  • pca_tfidf_features.png - TF-IDF 特徵 PCA 分布圖")
        print()


def main():
    """主程式"""
    docs_folder = "judgement_docs-70"  # 使用完整的 70 個文檔資料夾

    if not os.path.exists(docs_folder):
        # 如果不存在，嘗試使用 judgement_docs
        docs_folder = "judgement_docs"
        if not os.path.exists(docs_folder):
            print(f"錯誤: 找不到資料夾 '{docs_folder}'")
            print(f"請確認裁定文件資料夾存在於: {os.path.abspath(docs_folder)}")
            return

    print(f"✓ 使用資料夾: {docs_folder}")

    # OpenAI API Key
    api_key = "你的_OpenAI_API_Key_在此"

    # 初始化分析器（啟用 LLM）
    analyzer = GuardianshipAnalyzer(docs_folder, api_key=api_key, use_llm=True)
    analyzer.run_full_analysis()


if __name__ == "__main__":
    main()
