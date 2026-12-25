# quackstack
Shorts for the QuackStack YouTube channel.

- `queue/NNNN-name/` holds `video.mp4` and `meta.json` (title, description, categoryId).
- Once a day the **Publish next Short** action sends the first unposted video to YouTube through Buffer.
- `posted.json` records what was sent. Never delete entries: it prevents double posting.
- The Buffer key lives only in the repository secret `BUFFER_API_KEY`.
