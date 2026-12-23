# ShriSmriti 3B Coder Pro

**A free, offline, coding-specialist AI built for low-end devices.**

Created by **Abhijit Chowdhury**.

ShriSmriti 3B Coder Pro runs on a normal **4GB laptop and an Android phone, offline, with no internet, no API key, and no subscription after download.**

> Big models need data centres. ShriSmriti proves a small expert can do the job on the device you already own.

---

## Model

| Item | Detail |
|---|---|
| Model file | `ShriSmriti-3B-Coder-Pro-Q4_K_M.gguf` |
| Zip file | `ShriSmriti-3B-Coder-Pro.zip` |
| Size | 2,185,153,920 bytes |
| Score | 133/194 |
| Chat coding | 28/44 |
| Raw coding | 28/44 |
| Identity chat | 46/50 |
| Identity raw | 30/50 |
| Plan leakage | 0/44 |
| Best for | Stronger, larger, slower on low-end devices |
| Creator | Abhijit Chowdhury |
| Language | English and some Hinglish |

---

## Download zip from Hugging Face — step by step

Zip is uploaded on Hugging Face, not GitHub. This is a separate zip for this model only.

**1. Download by command:**
```bash
wget -O ShriSmriti-3B-Coder-Pro.zip https://huggingface.co/investtherapy/shrismriti_3b_Coder/resolve/main/ShriSmriti-3B-Coder-Pro.zip
```
If wget is not available, open Hugging Face in browser, go to Files, download `ShriSmriti-3B-Coder-Pro.zip`.

**2. Unzip:**
```bash
unzip ShriSmriti-3B-Coder-Pro.zip
```
Android Termux tools if needed:
```bash
pkg install unzip wget python -y
```
Ubuntu laptop:
```bash
sudo apt update && sudo apt install -y unzip wget python3 python3-pip
```

**3. Go to folder and check files:**
```bash
cd ShriSmriti-3B-Coder-Pro
ls -lh
ls -lh ShriSmriti-3B-Coder-Pro-Q4_K_M.gguf
```
Model size must be **2,185,153,920 bytes**.

---

## What is inside the zip

```
ShriSmriti-3B-Coder-Pro/
├── ShriSmriti-3B-Coder-Pro-Q4_K_M.gguf
├── Shrismriti_run_agent.py
├── Shrismriti_agent_loop.py
├── Shrismriti_interface_server.py
├── index.html
├── prompt_filter.py
├── retriever.py
├── ShriSmriti-Library/
├── LICENSE
└── README.md
```

---

## Install Python and check llama.cpp

Android Termux:
```bash
pkg update && pkg install python wget unzip -y
python --version
```

Ubuntu laptop:
```bash
sudo apt update && sudo apt install -y python3 python3-pip wget unzip
python3 --version
```

Windows laptop: install Python from python.org, tick Add Python to PATH, then:
```powershell
python --version
```

Check llama.cpp:
```bash
llama-completion --help
```
If command not found, install/build llama.cpp first, then come back to this folder.

---

## Run by command

Small code test:
```bash
python Shrismriti_run_agent.py --model ShriSmriti-3B-Coder-Pro-Q4_K_M.gguf --library ShriSmriti-Library --request "Write Python code for is_even" --max-tokens 150 --context 2048 --temperature 0
```

Hinglish code test:
```bash
python Shrismriti_run_agent.py --model ShriSmriti-3B-Coder-Pro-Q4_K_M.gguf --library ShriSmriti-Library --request "Python me list ka sabse bada number nikalo bina max() use kiye, sirf code do." --max-tokens 120 --context 2048 --temperature 0
```

Build web page:
```bash
python Shrismriti_run_agent.py --model ShriSmriti-3B-Coder-Pro-Q4_K_M.gguf --library ShriSmriti-Library --request "Build a landing page for a bakery called Sweet Treats with a hero section, a menu of 3 items with prices, and a footer" --max-tokens 900 --context 2048 --temperature 0 --output bakery.html
```
Output `bakery.html` saves in this same folder. Open it in browser.

---

## Detailed prompt tip

Give exact details in your prompt: name, items, prices, sections and timing. Detailed prompt runs faster because library and memory stay off, and exact details are preserved better. Do not expect the model to invent correct unknown details.

## If something fails

- Check model file name and size in this folder.
- Check `llama-completion --help` works.
- Keep context 2048 on low-end phone/laptop.
- Give exact details, shorter prompt, and wait — long pages take minutes and phone heat slows generation.
- Report exact prompt and output for V2 feedback.

## Use the interface

Start interface from this folder:
```bash
python Shrismriti_interface_server.py --port 8000
```

Open browser:
```
http://localhost:8000
```

Type coding request and wait. Long page generation can take minutes on phone. Keep Termux/terminal open while interface runs. Stop with `Ctrl + C`.

---

## Fresh test results

Passed: AK Bakery landing page (detailed and medium prompt, round 0), CSS navbar, Hinglish largest, portfolio structure.

Partial: portfolio details invented where not given; AK Bakery detailed page missed opening time.

Failed: login page returned Python code instead of web page.

---

## Limitations

ShriSmriti Coder V1 is an honest beta, not perfect. Hinglish identity from weights is weak, LaTeX and multi-page websites are V2 work, exact details may be missed or invented when details are not given, some interactive pages may fail, and speed depends on device heat, RAM and prompt size.

V2 is planned with better speed, stronger Hinglish support, and improved website generation. No date is promised.

## Feedback

Report bug, wrong code, slow answer, missing feature, wrong identity, invented detail or any error with exact prompt, exact output, Lite/Pro name, device RAM and command used. Feedback helps train V2 better. Private code/data will not be used for training without permission.

## Support

ShriSmriti Coder V1 is a one-person project by Abhijit Chowdhury, built on a low-end laptop and phone with free tools. Your support will help continue building, testing and improving upcoming projects. Support is optional. First use the model, check honest results, and support only if it truly helps you.

Support: https://paypal.me/abhijitchowdhury013

---

## Disclaimer — please read this first

- **ShriSmriti Coder V1 is an experimental prototype and honest beta, not a finished product.**
- **It is not perfect. It can write wrong, incomplete, or insecure code. Always read, test, and check generated code before live use.**
- **Do not use it for critical work** like banking, payments, medical, safety, or real user data without safe testing.
- **Use at your own risk**, without warranty. Abhijit Chowdhury is not responsible for loss or damage from using this model, code, interface, or output.
- **No guarantee of results.** Speed, accuracy, and quality vary by device, task, prompt, RAM and heat.
- **Not affiliated with any big company.** ShriSmriti is independent and not connected to Google, Meta, Microsoft, OpenAI, Alibaba, or the Qwen team.
- **Your data stays on your device** when you run offline.
- **Respect law and other people's work.** Do not copy code, break into systems, cheat in exams, or do anything illegal.
- By downloading or using ShriSmriti, you agree to use it at your own risk and check output before relying on it.

## Base model and licence

ShriSmriti Coder is a fine-tune of Qwen2.5-Coder-3B by the Qwen team at Alibaba. The model weights remain subject to the Qwen Research License Agreement: non-commercial research and evaluation use only; commercial use requires a separate license from Alibaba Cloud; redistribution must include the agreement, attribution, and modification notices. ShriSmriti is created by Abhijit Chowdhury. System code is MIT, by Abhijit Chowdhury.

---

**ShriSmriti — small model, expert coder, your device, offline, free.**
