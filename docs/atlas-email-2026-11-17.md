# Письмо авторам атласа ICEBERG (черновик, 17.11.2026)

Кому: coleyms@mit.edu (адрес «Report an issue» на https://iceberg-ms.mit.edu/).
Отправляет пользователь со своей почты. Перед отправкой подставить имя, аффилиацию (если есть) и почту аккаунта на сайте атласа.

Что на сайте сказано и чего нет (проверено 17.11): лицензии и условий использования предсказанных спектров нет; структуры NIST'23 исключены
из открытой части; массовый доступ — WebDAV `https://iceberg-ms.mit.edu/dav/` по логину WebUI (как получить логин — не сказано);
просят цитировать Wang et al., bioRxiv 2025, doi 10.1101/2025.05.28.656653.

---

**Subject:** ICEBERG PubChem atlas — bulk access to the public part and permission to share a small subset (Kaggle CASMI 2026)

Dear Coley group,

Thank you for the ICEBERG PubChem atlas. I am a participant in the Enveda CASMI 2026 competition on Kaggle (molecule identification
from timsTOF MS/MS spectra; non-commercial, the solutions are published at the end). We use the public part of the atlas as a
candidate scorer: the cosine between a query spectrum and the atlas spectrum of each candidate structure. On held-out
natural-product structures it ranks isomers clearly better than the forward models we can run inside the competition notebook,
and it gave our first real improvement on the leaderboard. We cite Wang et al., bioRxiv 2025 (10.1101/2025.05.28.656653) in the
solution write-up.

I would like to ask three things.

1. **Bulk access to the public part.** The competition notebook runs offline, so the spectra have to be packaged in advance for
   every structure that may appear as a candidate: about 150,000 natural-product structures (LOTUS / COCONUT), [M+H]+ and
   [M-H]-, and ideally a few hundred thousand more. Could you give my account read access to `/dav/public/`, or tell me the
   preferred way to fetch a list of structures in bulk? I only need the public part; nothing from NIST'23.

2. **Our current usage, in case it is a problem.** So far I have been using the public per-structure endpoint
   (`/api/query_smiles`) strictly one request at a time, with a pause, backing off on HTTP 429 as the server asks. About
   30,000 structures have been fetched this way since 16 November. If this load is unwelcome, or if you prefer a lower rate or
   a different endpoint, please tell me and I will stop or adjust immediately.

3. **Permission to redistribute a derived subset.** The competition rules require external data to be available to all
   participants. The site does not state a licence for the predicted spectra. May we publish a Kaggle dataset with a reduced
   form of the spectra for our candidate structures (one merged spectrum per structure: m/z and intensity of up to 150 peaks,
   keyed by the first InChIKey block), with attribution to the atlas and the paper? If you would rather we did not, we will
   keep it private and point other participants to your site instead — please tell us which you prefer.

I am happy to share what we measured (how the atlas scores compare with the public ICEBERG / GLACIER checkpoints on timsTOF
natural-product spectra) if that is useful to you.

Thank you for your time,
[Имя Фамилия]
[Kaggle: kratosyan, команда RUBlevka] · [почта аккаунта на iceberg-ms.mit.edu, если заведён]
