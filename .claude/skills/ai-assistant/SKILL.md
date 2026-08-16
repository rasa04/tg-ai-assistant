---
name: ai-assistant
description: Use when the user wants a file (or short text) delivered to their personal Telegram via the assistant bot — "скинь мне в телегу", "отправь файл в телеграм", "пришли лог себе в тг", "скинь мне этот файл". Also covers checking and restarting the assistant bot itself ("бот сдох", "перезапусти бота", "подними бота"). Sends straight through the Telegram Bot API using the token from the bot's .env; does not require the bot process to be alive.
---

# ai-assistant

Проект бота: `~/lab/ai/assistant` — корень репозитория, тот,
где лежит `bot.py` (на другой машине путь свой, дальше подставлять его). Токен и
получатель берутся из его `.env`: `TELEGRAM_BOT_TOKEN` и `OWNER_CHAT_ID`.

Получателя брать **только** из `OWNER_CHAT_ID`, не первым элементом
`AUTHORIZED_USERS`: там несколько аккаунтов владельца, и первый — не тот, кому
нужно писать. Нет `OWNER_CHAT_ID` — команды ниже упадут с внятной ошибкой, это и
надо: молча написать не тому хуже.

Отправка идёт напрямую в Bot API — **процесс бота для этого не нужен**, он
может быть потушен.

## Отправить файл

Всегда с повторами: одиночный `curl` регулярно упирается в глухую загрузку (см.
ниже), и без цикла отправка «не проходит» на ровном месте.

```bash
cd ~/lab/ai/assistant && set -a && . ./.env && set +a && \
for i in 1 2 3 4 5; do
  curl -sf --max-time 200 -F chat_id="${OWNER_CHAT_ID:?не задан в .env}" \
    -F document=@"ПУТЬ/К/ФАЙЛУ" \
    "https://api.telegram.org/bot$TELEGRAM_BOT_TOKEN/sendDocument" -o /dev/null \
    && { echo "sent (попытка $i)"; break; }
  echo "попытка $i не прошла"; sleep 45
done
```

Несколько файлов — повторить цикл для каждого (media group не нужен).
Подпись: добавить `-F caption="..."`.

Лимит Bot API — 50 МБ. Больше: сжать (`gzip`, `tar -czf`) в
`/tmp` и отправить архив.

### Загрузка встала — это не код и не файл

Симптом: `getMe` и `sendMessage` отвечают за секунды, а `sendDocument` замирает
на 128 КБ (это размер буфера сокета: дальняя сторона перестала читать тело) и
отваливается по `--max-time` с кодом 28, 55 или 56.

Разобрано замерами 13.08.2026 — виновата не машина:

- **не MTU**: путь до 149.154.166.110 держит пакеты 1500 с DF;
- **не IPv6**: маршрута по v6 до Telegram нет вовсе, curl и так идёт по v4;
- **не песочница**: мимо неё падает так же;
- **не параллель**: три одновременные загрузки по 2,9 МБ проходят за 1,6 с;
- **не размер и не объём**: восемь загрузок 2,9 МБ подряд (23 МБ) — все за
  1,4–3,2 с, деградации нет.

Это транзитный затык на пути к Telegram: держится десятками минут, потом сам
проходит. Лечится только повтором — в тот раз ушло с третьей попытки. Скорость
на этом канале скачет в шесть раз (те же 2,9 МБ: 1,5 / 2,1 / 6,4 / 9,3 с), так
что `--max-time` меньше двух минут ставить не надо.

## Отправить текст

```bash
cd ~/lab/ai/assistant && set -a && . ./.env && set +a && \
curl -sf -F chat_id="${OWNER_CHAT_ID:?не задан в .env}" -F text="ТЕКСТ" \
  "https://api.telegram.org/bot$TELEGRAM_BOT_TOKEN/sendMessage" -o /dev/null && echo sent
```

Больше 4096 символов — отправлять файлом, а не текстом.

## Бот жив?

```bash
pgrep -f 'bot\.py'
```

Пусто — не запущен. Больше одного PID — **это авария**: Telegram отдаёт
`getUpdates` только одному поллеру, второй будет отбирать апдейты. Убить
лишние по PID.

## Перезапуск

Убивать **строго по PID**, а не `pkill -f` — паттерн промахивается мимо
процесса, и получаются два поллера на один токен.

```bash
cd ~/lab/ai/assistant
for pid in $(pgrep -f 'bot\.py'); do kill "$pid"; done
sleep 2; pgrep -f 'bot\.py' || echo "остановлен"   # пусто = чисто
nohup venv/bin/python bot.py >> bot.stdout.log 2>&1 &
sleep 5; tail -3 bot.log                            # ждём "Application started"
```

Если после `sleep 2` PID всё ещё висит — `kill -9 <PID>`, и только потом
поднимать: два процесса на одном токене хуже, чем потушенный бот.

## Если не поднимается

- `tail -30 bot.log` — там же и причина падения (`Providers ready` не
  появилось → упало на ключах провайдеров, `Conflict` → уже кто-то поллит).
- Ключи и id — только в `.env`, в git его нет; шаблон — `.env.dist`.
