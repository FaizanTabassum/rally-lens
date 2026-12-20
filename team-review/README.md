# Team review

This is a mirror of the custom code in the hosted project. Use a Vinext Cloudflare Worker with D1 bound as DB, run the SQL migration, and dispatch /api/review and /api/training to review(request,env) before the framework handler. Set TRAINER_TOKEN as a private Worker secret. Change the video list in worker/review.ts to expand the queue. Keep existing IDs while assignments are open.

Reviewers use one browser profile each. Choose a moment, player position and racket hand, then tap a shot to save. A browser key restores the assignment. Losing that key can strand a partially marked video. Untouched open jobs expire after 30 minutes without a heartbeat. Closing a video permanently removes it from circulation. Anyone with the link can contribute, so validate labels before releasing models.

On the owner's laptop, set URL in trainer/team.py to your deployment's /api/training endpoint. Store the matching secret in trainer/private/team.key with mode 600. Run trainer/server.py with its usual dependencies and certifi. It polls every minute and keeps local annotations on conflicts. The trainer groups moments by video, player and tenth of a second. Provide authorized, time-aligned trainer/private/videos/VIDEO_ID.mp4 files for pose extraction. Unknown racket hands remain pending. Review model quality before Android deployment.
