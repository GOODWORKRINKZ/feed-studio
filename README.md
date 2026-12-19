# feed-studio

Студия канала: берёт **ленту событий** (репозиторий, папку с фото и видео, любую ленту JSONL), находит в ней
**сюжеты**, пишет **раскадровку** и собирает **моушн-ролик**, обложку и подпись к посту. Код решает, что показать
и какие цифры верны; модель (когда подключена) только пишет слова, и код их проверяет.

Первый канал — [@robbox_project](https://t.me/robbox_project), дневник робота РОББОКС
(репозиторий проекта — [krikz/rob_box_project](https://github.com/krikz/rob_box_project)). Всё, что отличает
РОББОКС от другого канала, лежит в `profiles/robbox/`; движок про него не знает. Второй профиль —
`profiles/stackforce/` (дневник железа STACKFORCE): тот же движок, свой бренд и источники.

## Что умеет

| Часть | Где | Что делает |
|---|---|---|
| Источники | `feedstudio/sources/` | GitHub (влитые PR с описанием, закрытые issue, прогоны, коммиты), папка с фото и видео (EXIF-время), JSONL — всё в события одного вида |
| Редакция | `feedstudio/editorial.py` | события → сюжеты по темам профиля (или авто-темы по областям коммитов); кухня (сборки, пины, CI) — не тема; сила = новинки + свежесть + вес темы − уже показанное; находки без жаргона и суть из описаний (`gist`) |
| Дайджест и сюжет | `feedstudio/digest.py` | `weekly_board` — 3 сильнейших сюжета недели; `story_board` — один сюжет вглубь: хук-клип, деталь (2 клипа друг под другом) или схема/график, финал |
| Медиатека клипов | `feedstudio/library.py`, `profiles/<id>/media/library.json` + `library.json` в корне медиатеки | отрезки записей с темами, датой и приватностью; новые видео из `incoming/` режутся сами — главы по `<видео>.srt`, без них по склейкам — и ждут решения человека (`privacy: check` → `ok`); в ролик — только `ok`, звук не берётся никогда |
| Журнал показанного | `feedstudio/ledger.py` | что уже ушло: тема 6 суток со штрафом, клип 21 сутки не повторяется |
| Писатель | `feedstudio/writer.py` | модель (OpenAI-совместимый чат, MiniMax) переписывает тексты живым языком по узкой JSON-схеме; код проверяет длину, кухню, латиницу, числа только из фактов, имена из пояснений; не прошло дважды — остаётся текст кода |
| Раскадровка | `feedstudio/storyboard.py` | JSON → сцены `title`, `list`, `story`, `media`, `stat`, `clip`, `outro`. Цифра без источника (`source`) не рисуется; на кадрах со стенда — плашка «где снято» |
| Моушн | `feedstudio/motion.py` | Pillow + numpy → ffmpeg (H.264, AAC): появление и уход элементов, набегающие числа, LED-заголовки точками, GIF-маскот доигрывает до конца, видео-клипы в рамке, фото с Ken Burns, обложка (`poster_time`) |
| Темы оформления | `feedstudio/themes.py` | «Неон», «Чертёж», «LED-матрица», «Бумага»; чередуются по ключу поста, бренд может закрепить свои цвета |
| Виджеты | `feedstudio/widgets.py` | подъезд и следование, гости на экскурсии, «отжиг» клички, метки на потолке, столбики по дням, большое число, траектории прогона (истина и оценка робота, живой счётчик ошибки) |
| Музыка | `feedstudio/music.py` | папка треков: чередование по ключу ролика, самый громкий отрезок под длину |
| Рендер | `feedstudio/cli.py` | режет кадры на куски по процессам, склеивает без перекодирования, кладёт музыку и обложку `<ролик>.cover.jpg` |

Без браузера и GPU: Python 3.10+, Pillow ≥ 9.0, numpy и ffmpeg. Сюжетный пост РОББОКСа (1080×1920, 17 с) —
~27 с на 4 ядрах, дайджест недели (32–39 с) — ~45 с.

## Командная строка

```bash
pip install pillow numpy          # + ffmpeg в PATH
# лента -> раскадровка (GH_TOKEN для GitHub, MINIMAX_API_KEY для писателя)
python -m feedstudio.cli digest --profile profiles/robbox/profile.json --since 2026-12-12 --until 2026-12-19 \
    --out board.json --events events.jsonl --write
python -m feedstudio.cli story --profile profiles/robbox/profile.json --since 2026-12-12 --until 2026-12-19 \
    --out board.json --events events.jsonl --media /path/to/media --ledger ledger.json --write   # код 3 — сюжета нет
# раскадровка -> ролик + обложка
python -m feedstudio.cli render board.json story.mp4 --brand profiles/robbox/brand.json \
    --assets ../rob_box_project/docs/assets/animations --music tracks/ --workers 4
python -m feedstudio.cli frame board.json frame.png --brand profiles/robbox/brand.json --assets ... --at 12.5
# отметить отправленное
python -m feedstudio.cli ledger add board.json --ledger ledger.json --kind story
# медиатека: новые видео -> клипы на проверку (+ лист кадров), решение человека, контрольный лист
python -m feedstudio.cli library-scan --profile profiles/robbox/profile.json --media /path/to/media --sheet new.jpg [--json]
python -m feedstudio.cli library-set --media /path/to/media --id <клип> --privacy ok
python -m feedstudio.cli library-check --profile profiles/robbox/profile.json --media /path/to/media --out sheet.jpg --all --full
python -m pytest
```


## Фотодневник из обычной папки

`album` готовит локальный черновик **без GitHub, модели и токенов**. Берёт только фото и видео из указанных папок — `--folder`
(можно повторять) — либо источники `folder` из профиля. Выбирает последние читаемые файлы, показывает их в хронологическом порядке.
Дата фото — EXIF, иначе время файла; у видео — время файла. Это порядок материалов, а не подтверждение времени события.
Подписи можно дать в соседних `.txt` / `.md` или в `captions.json` (ключ — имя файла или путь от корня папки).
В кадре сохраняются края фото и видео; у видео берётся короткий отрывок с начала, исходный звук не используется.
Музыку можно добавить отдельно при рендере.

Готовый шаблон — профиль `photo-diary`. Менять тематический канал можно через профиль и бренд, не трогая движок:

```bash
python -m feedstudio.cli album --profile profiles/photo-diary/profile.json --folder /path/to/media \
    --out /path/to/exports/board.json --caption-out /path/to/exports/post.html --limit 6
python -m feedstudio.cli render /path/to/exports/board.json /path/to/exports/diary.mp4 \
    --brand profiles/photo-diary/brand.json --assets /path/to/media
```

Результат: MP4, JPEG-обложка и HTML-подпись. Выходной каталог лучше держать отдельно от исходников, чтобы прежние ролики
не попадали в следующую подборку. Неизвестный или повреждённый материал пропускается с предупреждением; если читаемого
материала нет, `album` возвращает код 3 и не пишет новый черновик. Режим **не публикует** и не проверяет кадры на лица,
имена или права на публикацию — это проверяется перед использованием черновика.

## Новый канал

Новая папка `profiles/<id>/`:

- `profile.json` — источники (`github`, `folder`, `jsonl`), расписание (дни, время, пояс, формат слота), гейт,
  редакция: аудитория, темы-сюжеты (области и слова), кухня, запреты (`forbidden_patterns`), разрешённая латиница,
  словарик для модели, теги, `digest`/`story` (подписи сцен, маскот, `where`/`where_mark`), `writer` (модель);
- `brand.json` — шрифт, палитра, имя, @канал (цвета можно закрепить от тем: `locked`);
- `media/library.json` — клипы (по желанию), маскот и музыка — где удобно.

Без тем в профиле редакция сама берёт самые частые области коммитов. Подключение к каналу (крон, черновик
владельцу с кнопками, публикация) — снаружи; пример — `scripts/telegram/studio_digest.sh` в rob_box_project.

## Профиль РОББОКСа

Вторник и четверг 11:00 (UTC+1) — сюжет, суббота 11:00 — дайджест недели; черновик владельцу за 3 ч до слота,
в канал — кнопкой владельца. Шрифт — PT Sans Bold (лицензия OFL, `profiles/robbox/fonts/`).

Баги и планы движка — [issues](https://github.com/GOODWORKRINKZ/feed-studio/issues); студия РОББОКСа — эпик
[#6310](https://github.com/krikz/rob_box_project/issues/6310). Лицензию репозитория выбирает владелец.
