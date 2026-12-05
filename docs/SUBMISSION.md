# How we hand in our work

This page has the rules of the organisers and our plan for Saturday.
The rules come from two pages of the organisers: "Submission details & form" and "Detailed agenda Dec 4-5". We read them on 5 December 2026.

All times are Stockholm time.

## The deadline

**Saturday 5 December 2026, 16:00. There are no extensions.**

We hand in with a Google Form. The organisers put the link to the form on the page "Submission details & form" on 5 December. One person fills in the form for the team.

## What we hand in

| # | What | The rules |
|---|---|---|
| 1 | A Google Slides deck | Six slides in a given order (see below). More slides are permitted. The name of the deck is the team name, the challenge and the track: `TeamName_Energy_Track3`. |
| 2 | A demo video | 45 to 60 seconds. A screen recording of the prototype with a voice that explains it. The video goes into slide 4 of the deck. We also give it as a separate file in the form. |
| 3 | A link to the prototype | Only if it is digital and public. Our repository is public: https://github.com/Macweese/fixathon |
| 4 | Photos (optional) | A photo of the team and some photos of the work. |

Every link and every file must have the setting **"Anyone with the link can view"**. The organisers say: "We can't review work we can't access."

## The six slides

The organisers ask for this order. They say that it helps the jury to compare the teams.

| Slide | The organisers ask for | What we put on it |
|---|---|---|
| 1. Title | Team name, the problem in one sentence, a visual that people remember | Team name. "Which data center is best for a compute job? We rank by price, carbon and hardware wear." |
| 2. The problem | The need or gap. Why it matters. Why there is no strong solution today. Why the problem is difficult. | Tools rank by price, and some by carbon. Hardware wear is not visible to the customer. It is difficult because failure data is private, and because the carbon of tomorrow is not known today. |
| 3. The solution | What we built. Where the AI does the work: be specific. The data and the sources. | The ranking tool. The machine learning model: the carbon forecast (LightGBM). The wear table: failure rates that we counted from the Titan GPU data. The data sources. What is real and what is an assumption. |
| 4. Demo | The video with the voice, in the slide. Below it, a link to the prototype. | The video. The link to the repository, and the link to the live app if we have one. |
| 5. Impact and next steps | Who gets a benefit? Where can it go? Why can it succeed? Is it possible to build? | The result of the replay. Who uses it. What a real operator must add: its own failure data and its own site values. |
| 6. Team | Who we are. The background and the skills of each person. | Three first-year computer science students. One line for each person. |

Tip from the organisers: "Treat your submission as if it were your actual pitch deck."

## The agenda of the organisers

| Day | Time | What |
|---|---|---|
| Saturday | 09:00 | Breakfast |
| Saturday | 11:00 to 13:00 | Expert feedback. Experts answer questions about the challenge, the technology and startups. |
| Saturday | 13:00 | Lunch |
| Saturday | **16:00** | **Deadline** |
| Saturday | 16:30 | Demos, pizza. The house closes at about 18:30 or 19:00. |

**Live demos on Saturday:** the organisers walk around and pick some teams. A team can also go to the organisers and ask for a place. The info desk is at the entrance.

## Our plan for Saturday

This is a proposal. Change it if the team does not agree.

| Time | What we do | Who |
|---|---|---|
| Before 10:30 | Merge the open pull requests. Each person gets the newest `main` and starts the app. Open the deck in Google Slides. Fill in slide 6. | All |
| 10:30 | Do the live demo one time, with a clock: 2 minutes. | All |
| 11:00 to 13:00 | Go to the experts. Show the app. Ask the questions below. Write the answers down. | All |
| 13:00 | Lunch. Decide which feedback goes into the deck. **From now on: text changes only. No new code.** | All |
| 13:30 | Final text of the deck and of the voice for the video. | Person 2 |
| 14:00 | Record the video. Three attempts are enough. If they fail, use the draft (see "How to record the video"). | Person 1 |
| 14:30 | Put the video into slide 4. Set the sharing of the deck and of the video. Open every link in a private browser window. | Person 3 |
| 15:00 | Fill in the form. | Person 3 |
| 15:30 | The form must be sent. We keep 30 minutes as a reserve. | Person 3 |

The organisers say: "Don't use the last minutes for big fixes."

## How to make the Google Slides deck

1. Open the draft of the deck. The link is in the team chat.
2. Download it as a PowerPoint file (`.pptx`): in the deck, select **Share**, then **Export**.
3. Open https://drive.google.com. Select **New**, then **File upload**. Select the file.
4. Open the file. Select **File**, then **Save as Google Slides**.
5. Give the deck its name: `TeamName_Energy_Track3`.
6. Select **Share**. Below "General access", select **Anyone with the link**, role **Viewer**.
7. Read every slide. Change the words into your own words.

**If step 1 or step 2 does not work:** use the copy in the repository, [deck/TeamName_Energy_Track3.pptx](deck/TeamName_Energy_Track3.pptx). It has the same eight slides, and you can change each text. Download the file and continue with step 3.

This copy was not tested in Google Slides. After step 4, look at every slide: is a text too long for its box? The deck uses the fonts Space Grotesk and Inter. Both are Google Fonts. If Google Slides shows a different font, that is not a problem.

## How to record the video

1. Get the newest `main` (`git pull`). Start the app: `streamlit run app.py`. Make sure that there is no red MOCK warning.
2. Make the browser window full screen. Close other tabs and all notifications.
3. Start a screen recording **with the microphone on**:
   - Windows 11: open the Snipping Tool, select the camera symbol, switch the microphone on.
   - macOS: press Shift + Command + 5, select **Options**, select the microphone.
4. Say the text and do the clicks. The text and the clicks are in [PITCH.md](PITCH.md).
5. Stop before 60 seconds. A video that is longer than 60 seconds breaks the rule.
6. Play the video. Can you hear every word? If not, record again.

**A draft of the video is in the repository:** [video/demo_draft_computer_voice.mp4](video/demo_draft_computer_voice.mp4). It is 58 seconds long. A program did the clicks of [PITCH.md](PITCH.md) in the real app, with the saved data. A computer voice says the text. The voice is "kristin" of the free program Piper. Its model card says that the recordings are in the public domain.

- Look at the draft before you record. It shows the clicks and the speed.
- Your own voice is better than a computer voice. Record your own video if you can.
- If there is no time, hand in the draft. The rules ask for a video of 45 to 60 seconds with a voice that explains the prototype. They do not say that the voice must be a person. We did not ask the organisers about this.
- Before you use the draft, play it one time with sound. Nobody in the team has listened to it yet.

## How to put the video into slide 4

1. Upload the video file to Google Drive.
2. Select **Share** for the video file. Select **Anyone with the link**, role **Viewer**. If you do not do this, the jury sees an error in place of the video.
3. In Google Slides, go to slide 4. Select **Insert**, then **Video**, then **Google Drive**. Select the file.
4. Below the video, write the link to the prototype.

## A public link to the app (optional)

The jury can then use the app in a browser. It takes about 10 minutes. It is free.

1. Open https://share.streamlit.io. Sign in with the GitHub account that owns the repository.
2. Select **Create app**, then **Deploy a public app from GitHub**.
3. Repository: `Macweese/fixathon`. Branch: `main`. Main file path: `app.py`.
4. Select **Deploy**. Wait until the app shows the page "Pick a site". The first start takes some minutes.
5. Copy the address of the app. Put it below the video in slide 4, and in the form.
6. Open the address in a private browser window. Check that there is no red MOCK warning.

A free app goes to sleep when nobody uses it for some time. Then the page shows a button that starts it again. Open the app one time shortly before the deadline.

If this does not work: do not lose time. The link to the repository is enough.

## Questions for the experts (11:00 to 13:00)

Ask the people from Rebase Energy first. They know the grid data.

1. "We calculate the carbon intensity from the generation in each zone. We do not count imports. Is that good enough for a first version?"
2. "We use the day-ahead price as the cost of electricity. Does a data center customer pay this price, or a fixed price?"
3. "Our failure rates come from one batch of GPU boards with a defect (the Titan supercomputer, 2012). Do operators have failure data for normal, newer GPUs? Would they share it?"
4. "Who is the real user: the customer who picks a site, or the operator who places the jobs?"
5. "Which number on our result slide do you not believe?"
6. For Rebase Energy: "We used the parameter `as_of` of your API to see the data as it was at 16:00 UTC. On 18 November, most German fuels had no values for 10:00 to 12:00 UTC at that time. How often does this happen? How does a live system know that an hour is complete?"
7. For Rebase Energy: "The day-ahead prices came to your API at about 12:35 or 13:35 UTC. Is that the normal delay?"

Write the answers down. An answer can change one sentence on a slide. It must not start new code after 13:00.

## Check before we send the form

- [ ] The deck has the name `TeamName_Energy_Track3`.
- [ ] The deck has the six slides in the given order.
- [ ] The video is between 45 and 60 seconds. The voice is clear.
- [ ] The video plays in slide 4 in a private browser window.
- [ ] The link to the prototype opens in a private browser window.
- [ ] The numbers in the deck are the same as the numbers in the app (page "Replay of the last weeks").
- [ ] The deck says which inputs are real data and which are assumptions.
- [ ] The video file is ready to upload in the form.
- [ ] The form is sent before 15:30. Keep a screenshot of the confirmation.
