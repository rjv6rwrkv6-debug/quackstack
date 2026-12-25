# quackstack
Shorts for the QuackStack YouTube channel.

- `queue/NNNN-name/` holds `video.mp4` and `meta.json` (title, description, categoryId).
- Three times a day the **Publish next Short** action sends the first unposted video to YouTube, directly or through Buffer (one per 24 h).
- `posted.json` records what was sent. Never delete entries: it prevents double posting.
- Keys live only in the repository secrets.
