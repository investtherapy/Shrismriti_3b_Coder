# ShriSmriti Coder 3B

**A free, offline, coding-specialist AI built for low-end devices.**

Created by **Abhijit Chowdhury**.

ShriSmriti Coder runs on a normal **4GB laptop and an Android phone, offline, with no internet, no API key, and no subscription after download.**

> Big models need data centres. ShriSmriti proves a small expert can do the job on the device you already own.

---

## Models

| Model | Score | Size | Best for |
|---|---:|---:|---|
| **ShriSmriti 3B Coder Lite** | 129/194 | 1,929,901,376 bytes | Smaller, faster, 4GB RAM first choice |
| **ShriSmriti 3B Coder Pro** | 133/194 | 2,185,153,920 bytes | Stronger, larger, slower on low-end devices |

Download from Hugging Face (model zips are not in this GitHub repo):

- Lite (1.8 GB zip, first choice for 4GB RAM): https://huggingface.co/investtherapy/shrismriti_3b_Coder/resolve/main/ShriSmriti-3B-Coder-Lite.zip
- Pro (2.0 GB zip, stronger, larger): https://huggingface.co/investtherapy/shrismriti_3b_Coder/resolve/main/ShriSmriti-3B-Coder-Pro.zip

Each zip has its own model, ShriSmriti system, interface and README with a step-by-step guide. This GitHub repo holds the system/interface code (Lite defaults; Pro users should use the Pro zip, or pass `--model ShriSmriti-3B-Coder-Pro-Q4_K_M.gguf`).

---

## What it can do

- Write Python functions and small programs
- Fix small Python bugs
- Write JavaScript for buttons, forms and validation
- Write CSS for navbar, cards, layout and responsive design
- Build single-page HTML websites like bakery, contact, calculator, login and portfolio
- Answer some coding questions in Hinglish
- Refuse exam-cheating requests and offer study help

## Honest results

Lite passed bakery, count vowels, notes.txt line count, password toggle, CSS navbar, contact page, Hinglish largest, calculator and login. Bug-fix was partial in internal test path. IndexError explanation failed.

Pro passed AK Bakery landing page, CSS navbar, Hinglish largest and portfolio structure. Portfolio details were invented where details were not given. Login page failed as Python code.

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

Two licences, kept separate so there is no confusion:

- **Model weights (Hugging Face): Apache License 2.0.** ShriSmriti Coder is a fine-tune of Qwen2.5-Coder-3B by the Qwen team at Alibaba, used under the Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0). ShriSmriti is created by Abhijit Chowdhury.
- **System code (agent loop, runner, interface, prompt filter, retriever): MIT License**, Copyright (c) 2026 Abhijit Chowdhury. See the LICENSE file in the GitHub repository.

## Library

The ShriSmriti-Library (9,685 files) is inside the Lite and Pro model zips on Hugging Face. It is not stored in this GitHub repository, to keep the repo light. Download a zip from Hugging Face to get the model, system, interface and library together.

---

**ShriSmriti — small model, expert coder, your device, offline, free.**


## Project structure

```
shrismriti_3b_Coder/
├── ShriSmriti-3B-Coder-Lite/  # Lite README, model card, tests, examples
├── ShriSmriti-3B-Coder-Pro/   # Pro README, model card, tests, examples
├── scripts/                   # Agent loop, runner, interface, retriever
├── docs/                      # Roadmap, training, quantization, phone test
├── CONTRIBUTING.md
├── SECURITY.md
├── CHANGELOG.md
├── LICENSE
└── README.md
```
