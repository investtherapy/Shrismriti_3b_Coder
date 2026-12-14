# ShriSmriti 3B Coder Lite — Limitations (V1 beta)

Honest beta, not perfect. Known limits:

- Hinglish identity from the weights is weak; the system has an identity safety net, which is not weights proof.
- LaTeX and multi-page websites are V2 work, not V1 strengths.
- Exact details (name, number, price) can be missed, and details not given can be invented — see the Pro portfolio example note.
- IndexError explanation failed in fresh testing (Lite); Pro login page returned Python instead of a web page.
- Speed depends on device heat, RAM and prompt size; large pages can take minutes on a phone.
- Generated code can be wrong, incomplete or insecure. Check it before use; do not use for critical work without review.

V2 is planned with better speed, stronger Hinglish support and improved website generation. No date is promised. Report bugs with the exact prompt and output.
