# CASMI: запуск o524sf (o524s 0.537 + второй проход атласа)

Займёт ~1 ч GPU на коммит + 6–8 ч скоринга на стороне Kaggle (скоринг квоту не ест).

**Ашот, до передачи:** открыть доступ сокоманднику к двум приватным датасетам —
kaggle.com/datasets/kratosyan/casmi-atlas-store-33k и kaggle.com/datasets/kratosyan/casmi-atlas-store-full →
Settings → Sharing → добавить ник (Can view).

**Сокомандник:**
1. Открыть kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap → **Copy & Edit** (так подтянутся все 23 датасета и входной ноутбук).
2. В редакторе: **File → Import Notebook** → загрузить `casmi26-fork-o524sf.ipynb` (лежит рядом в этой папке: открыть файл на GitHub → Download raw file) (код заменится целиком).
   Проверить справа во вкладке Input, что входы остались (≈ 25 штук + данные соревнования).
3. **Add Input** → добавить два датасета: `kratosyan/casmi-atlas-store-33k` и `kratosyan/casmi-atlas-store-full`.
4. Settings: **Accelerator — GPU T4 x2** (или T4), **Internet — Off**.
5. **Save Version → Save & Run All (Commit)**.
6. Когда закончится — в логе должны быть строки `ALEAD APPLIED`, `ALEAD2 APPLIED` и `ALEAD END`, без ошибок.
   Если ошибка или `ALEAD2` нет — прислать лог Ашоту, не сабмитить.
7. Сабмит: в версии ноутбука **Output → Submit to Competition** (файл `submission.csv`), описание: `o524sf`.
   Сабмит идёт в общий командный лимит 5 в день — время согласовать с Ашотом.
