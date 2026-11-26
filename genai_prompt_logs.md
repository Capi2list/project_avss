# Generative AI Prompt Logs — AVSS Demonstration Notebooks

## Scope and model information

- **Tool:** OpenAI ChatGPT / Codex.
- **Model information:** GPT-6.1 Sol High.
- **Scope:** preparation and revision of the AVSS demonstration and evaluation notebooks: `avss_demo.ipynb`, `avss_inference_metrics.ipynb`, and `draft_demo.ipynb`.
- **Tasks:** notebook setup and dependency installation; loading pretrained checkpoints; selecting separators; generating two output audio tracks; running repository inference on a labelled CustomDataset; collecting and presenting evaluation metrics; adapting notebook preparation for Kaggle and Google Colab.
- **Dates:** individual message timestamps are unavailable in the transcript and have not been inferred.

## 1. Demonstration notebook requirements

### Introductory request — reconstructed from the user's clarification

```text
Сделай демоноутбук для инференса модели из проекта в скинутом архиве.
```

### Prompt 1 — Notebook inputs and two-speaker output

```text
Надо сделать демоноутбук в котором все будет

Этот демоноутбук должен получать или путь до папки с видео/до папки с уже извлеченными эмбеддинагами

и путь до mixd записей (также папки)

и сохранять по 2 записи на каждую mixer запись

Напишешь такой демо ноут?
```

### Prompt 2 — Output folder layout

```text
Не не не лучше папку и в папке 2 аудио
```

### Prompt 3 — NPZ inputs

```text
так ладно, считай что видео не будет
будут только .npz файлы
выдай теперь скрипт
```

### Prompt 4 — Keep the implementation in a notebook

```text
Не не не
скрипт имеется ввиду в демоблокноте
```

### Prompt 5 — Demonstration and full-dataset modes

```text
Причем там бы 2 режима
первый демонстрация работы
2 чисто посчитать для всех данных
```

## 2. Checkpoint downloading and model selection

### Prompt 6 — Hugging Face repository reference

```text
https://huggingface.co/capibucca/project_avss/tree/main
```

### Prompt 7 — Download missing inference weights

```text
Хотелось бы, чтобы наш демо блокнот все необходимые веса для инференса (если их еще нет) тянул отсюда https://huggingface.co/capibucca/project_avss/tree/main
```

### Prompt 8 — Shared visual checkpoint and multiple separators

```text
Не погоди, энкодер для изображений всегда `lrw_resnet18_dctcn_video_boundary.pth` (без него не извлечь эмбеддинги)

А вот разные веса как ты можешь понять это разные модели и хотелось бы чтобы он запускался для всех вариантов и тянул из hugging face нужные веса
```

### Prompt 9 — Recompute visual embeddings

```text
Ну у тебя есть код для извлечения эмбеддингов по ходу
Вот для этого нужны указанные веса

И да они подходят для всех сепараторов, но извлекаются не один раз, а всегда
```

### Prompt 10 — Download the lip-reading checkpoint as well

```text
Я же сказал что lipreading checkpoint тоже надо с hugging face грузить
```

### Prompt 11 — Model selection location

```text
А в каком месте мы выбираем какую модель грузить и какой использовать вариант?
```

### Prompt 12 — All models or a selected model

```text
Ммм, а добавь возможность или прогонять все или только выбранную модель
```

### Prompt 13 — Simplify selection variables

```text
Может как-то без лишней переменной SELECTED_MODEL обойдемся, вряд-ли будет модель с именнем all
```

### Prompt 14 — Select a list of models

```text
А может тогда авообще через dict или массив передавать все модели которые хотелось бы инферить (т.е all это просто все, одна это массив длины 1 и подобное)
```

## 3. Repository setup and dependency order

### Prompt 15 — Clone the repository and initialize submodules

```text
Вообщем ноутбук должен еще и клонировать репозиторий с исходным кодом (видимо консольным !git clone)

И после clone делать еще такое: git submodule update --init --recursive
```

### Prompt 16 — Project directory configuration

```text
а project dir то нужно, мы же как бы его клонируем?
```

### Prompt 17 — Install dependencies before importing them

```text
Смотри в чем проблема
Все работает, но ты в инициализации уже ссылаешься на библиотеки, которые могут быть поставленные через requirements.txt репозитория (перед тем как складировать и получить сабмодули)
Сначала надо склонировать, получить сабмодули
поставить requirements.txt pip install -r requirements.txt и потом уже делать остальную логику
```

## 4. Evaluation notebook and metrics

### Prompt 18 — Reuse preparation for repository inference on labelled data

```text
Это блокнот для генерации аудио

Сделай вот буквально по такой же схеме (последовательность подготовки)
Но блокнот для запуска inference.py в репозитории и получение метрик (считай это как например с val сетом)

Но путь до такого сета и его разметки задай также через переменные
```

### Prompt 19 — Use the repository implementation and add the other metrics

```text
https://github.com/Capi2list/project_avss.git

вот как раз репозиторий где уже корректный вариант inference.py сделан (как минимум метрики получаем)

Но также укажи (ну или через блокнот) добавь подсчет не только snri но и остальных метрик
```

### Prompt 20 — Polish the working Kaggle/Colab notebook

```text
Доведи этот ноутбук до ума

Пока что: он очень сырой, но он точно работает в каггле, точно евалит модель на CustomDataset, точно считает метрики и точно это делает в колабовских средах
```

The last request was accompanied by `draft_demo.ipynb`; the earlier evaluation notebook `avss_inference_metrics.ipynb` was also available as context.
