# Phone test (13-14 Dec 2026)

Tested on an Android phone (6GB, Dimensity 6100+) and targeted at 4GB devices. Lite and Pro folders, file sizes and SHA256 were verified on the phone before testing.

Lite + system fresh results: bakery, count_vowels, notes.txt, password toggle, CSS navbar, contact, Hinglish largest, calculator and login passed; bug-fix partial in the internal test path; IndexError failed. Pro spot-checks: CSS navbar and Hinglish largest passed, AK Bakery and portfolio structure passed (portfolio details invented), login page failed as Python code.

Large pages can take minutes and slow further when the phone heats up; that is a stated V1 limitation. Full per-test detail is in each model's tests/ folder and examples/.
