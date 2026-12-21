# First use in Codex desktop

Open [the worksheet](index.html) locally. Append `#ru` or `#en` to its file URL or change language before starting. The page needs no server, saves nothing in browser storage and makes no requests. The task itself runs in Codex and requires an active account, internet access for setup, an empty disposable workspace, and Python 3.12. This version pins the example and installation guide to [6a00609](https://github.com/moti4k/RigorML/tree/6a006095542f7a11d7866ca688fca81a7d7ec51f).

Откройте [локальную анкету](index.html) и выберите язык. Сама анкета не подключается к сети. Для задания нужны Codex, отдельная пустая папка, интернет при установке и Python 3.12. Не передавайте ключи, чаты или рабочие файлы. Участник может остановиться, посмотреть содержимое файла с ответами и решить, стоит ли его передавать.

## Observer protocol

Invite independent first-time volunteers with informed agreement. Keep an anonymous count of consenting starts, including those without a submitted response. Allow one run per person. Do not mix developer tests or simulated sessions with the returned files. Let people see the worksheet only until the run ends. Offer no troubleshooting until they record success or stop.

1. Begin just before sending the copied request. Stop when the verified report is visible or the participant gives up. Record actual elapsed time including installation. Keep the tab open. A reload loses the form.
2. Count requests to clarify the task separately from permissions. Count each manual fix or extra terminal command the participant had to perform. Exclude ordinary navigation, the first message and the study form itself.
3. Check the score against the final evaluation in the participant's own report with their agreement. Record a separate count of confirmed matches using the displayed precision. Do not collect transcripts, paths or model files. A number in the export alone cannot verify the result.
4. Save only voluntarily shared JSON outside the repository. Replace 4 in this example with all observed starts, including incomplete ones. Omit the file arguments if there are no returns.

```bash
python benchmarks/system/auto/first_use/summary.py --started 4 /private/responses/first-*.json
```

Report counts, time for all responses and for successes separately, clarification and repair totals, score checks, and comprehension by question. Missing exports remain unknown. The ID detects repeat files only. It cannot verify participation or independence. Stops use codes 1–5 for setup, training, verification, opening the report and other. The three questions check direction of log loss, held-out evaluation and transfer to new writers. This exercise measures one starting path on one example. It does not evaluate arbitrary existing projects or establish model superiority.
