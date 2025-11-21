# 以自然語言處理讀取裁定文本-概念驗證

## How to use
- 確認有安裝python後，跑以下指令
- 在`guardianship_analysis.py`，將OpenAI_API_Key貼上"你的_OpenAI_API_Key_在此"
  
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python judgement_scrawler.py
python guardianship_analysis.py
```

## judgement_scrawler
- 取用[Judgement Crawler](https://github.com/samttoo22-MewCat/judgement-scrawler/)之開源程式碼