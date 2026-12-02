# Бинарники FFmpeg

Исполняемые файлы FFmpeg **не хранятся в git**. Приложение сначала ищет их
в этой папке, а затем в системном `PATH`.

## Windows

Положите сюда два файла:

- `ffmpeg.exe`
- `ffprobe.exe`

Свежую сборку для Windows можно скачать здесь:

- https://www.gyan.dev/ffmpeg/builds/
- https://github.com/BtbN/FFmpeg-Builds/releases

## Linux / macOS

Положите в эту папку нативные бинарники `ffmpeg` и `ffprobe` и сделайте их
исполняемыми:

```bash
chmod +x ffmpeg/ffmpeg ffmpeg/ffprobe
```

Либо установите FFmpeg системно, например:

```bash
sudo apt install ffmpeg
```

Windows-файлы `.exe` в этой папке под Linux игнорируются.
