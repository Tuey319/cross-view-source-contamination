Sent by the student on 2026-11-15 (about 17:59 local time) to realiad4ad@outlook.com. Awaiting reply. Text as sent (signed with first name):

Subject: Real-IAD: what does the numeric specimen id denote?

Dear Real-IAD authors,

I am an undergraduate researcher using Real-IAD (CVPR 2024) to study how the source view affects multi-view anomaly scores. Thank you for releasing the dataset.

I have three questions about the metadata in `realiad_jsons`:

1. Does the numeric id in an image path (for example `OK/S0001/...` and `NG/<defect>/S0001/...`) denote one physical part? In other words, if the same id appears in an OK folder and in an NG folder, is it the same specimen captured before and after a defect, or are ids assigned independently per folder?
2. If ids do denote physical parts, were the OK and NG captures of the same part taken in one session or in separate sessions? Was the part re-placed between captures?
3. Are there repeated captures of the same part in the same state (same defect status), which could be used to estimate re-capture noise?

Why I ask: in a retrieval check on audiojack (256 px), the image with the same id ranked first among 493 ids in 0.7% of 1,226 queries (median rank 337). That suggests ids do not denote the same part, but I would rather not rely on that inference.

Best regards,
[name, affiliation]
