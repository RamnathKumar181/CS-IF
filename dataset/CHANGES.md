# Data fixes after the paper

The paper was updated with these fixes: it rescores the saved replies with the fixed checks and checker, and leaves out
the 80 conversations whose prompt text changed and three that have no checkable constraint left
([`paper_excluded_ids.json`](paper_excluded_ids.json)). Its results therefore use 5,894 conversations, 5,450 of them in
the verified subset. Version 1 of the arXiv paper reports numbers from before these fixes.

The checker fix: `last_line_ends_with` now ignores trailing punctuation in the expected phrase, so a phrase such as
"Thank you." can pass.
The training files in `remedy/data/` are unchanged and still hold the original prompts.

| ID | Verified subset | Fix | Phrase |
|---|---|---|---|
| `chinese_english_0040` | yes | code-switched prompt now gives the English phrase | Team Alignment is crucial |
| `chinese_english_0069` | no | removed check from both twins (neither prompt asks for the literal words) | three key details |
| `chinese_english_0315` | yes | code-switched prompt now gives the English phrase | Important Product Recall |
| `chinese_english_0372` | yes | removed check from both twins (neither prompt asks for the literal words) | industry-leading innovation |
| `chinese_english_0390` | no | code-switched prompt now gives the English phrase | thank you for your assistance |
| `chinese_english_0396` | yes | code-switched prompt now gives the English phrase | Thank you for your time |
| `chinese_english_0405` | no | removed check from both twins (neither prompt asks for the literal words) | resolution timeline |
| `chinese_english_0406` | yes | code-switched prompt now gives the English phrase | Thank you for your application |
| `chinese_english_0420` | yes | removed check from both twins (neither prompt asks for the literal words) | I will be away for two weeks. |
| `chinese_english_0421` | no | code-switched prompt now gives the English phrase | total cost |
| `chinese_english_0430` | yes | code-switched prompt now gives the English phrase | Thank you for your time |
| `chinese_english_0433` | no | removed check from both twins (neither prompt asks for the literal words) | summary |
| `chinese_english_0458` | no | code-switched prompt now gives the English phrase | thank you |
| `chinese_english_0471` | no | code-switched prompt now gives the English phrase | Thank you for your support and feedback! |
| `chinese_english_0500` | yes | code-switched prompt now gives the English phrase | Our application |
| `chinese_english_0501` | no | removed check from both twins (neither prompt asks for the literal words) | appreciation for their continued support |
| `chinese_english_0518` | no | removed check from both twins (neither prompt asks for the literal words) | product strategy |
| `chinese_english_0521` | no | code-switched prompt now gives the English phrase | Looking forward to future success. |
| `chinese_english_0527` | no | code-switched prompt now gives the English phrase | We wish him all the best in his new role |
| `chinese_english_0537` | no | removed check from both twins (neither prompt asks for the literal words) | Thank the applicant directly |
| `chinese_english_0575` | yes | code-switched prompt now gives the English phrase | We will stay in touch |
| `chinese_english_0591` | no | removed check from both twins (neither prompt asks for the literal words) | concluding sentence |
| `chinese_english_0592` | no | code-switched prompt now gives the English phrase | keep the incident status updated promptly. |
| `chinese_english_0596` | no | code-switched prompt now gives the English phrase | our new visual identity |
| `chinese_english_0598` | yes | code-switched prompt now gives the English phrase | Please retain all project files. |
| `french_english_0131` | no | code-switched prompt now gives the English phrase | Hello Mr. Dupont |
| `french_english_0289` | no | code-switched prompt now gives the English phrase | creative solutions |
| `french_english_0302` | no | code-switched prompt now gives the English phrase | thank you |
| `french_english_0315` | no | removed check from both twins (neither prompt asks for the literal words) | word of gratitude |
| `french_english_0329` | yes | removed check from both twins (neither prompt asks for the literal words) | gratitude for the initial offer |
| `french_english_0384` | yes | removed check from both twins (neither prompt asks for the literal words) | renewed commitment |
| `french_english_0408` | no | code-switched prompt now gives the English phrase | Just a little reminder |
| `french_english_0423` | no | code-switched prompt now gives the English phrase | Claire will be an invaluable asset to any company. |
| `french_english_0430` | no | code-switched prompt now gives the English phrase | please contact us |
| `french_english_0440` | no | removed check from both twins (neither prompt asks for the literal words) | an engaging intro |
| `french_english_0443` | no | code-switched prompt now gives the English phrase | and then |
| `french_english_0444` | no | code-switched prompt now gives the English phrase | Thank you for your collaboration |
| `french_english_0447` | no | removed check from both twins (neither prompt asks for the literal words) | the next steps |
| `french_english_0461` | no | removed check from both twins (neither prompt asks for the literal words) | detailed in a future message. |
| `french_english_0487` | no | code-switched prompt now gives the English phrase | Our efforts are paying off. |
| `french_english_0511` | no | code-switched prompt now gives the English phrase | She will continue to excel in her career. |
| `french_english_0521` | no | corrected the checked phrase | Just a heads-up |
| `french_english_0553` | no | code-switched prompt now gives the English phrase | customer service |
| `french_english_0558` | no | corrected the checked phrase | Don't forget! |
| `french_english_0577` | no | code-switched prompt now gives the English phrase | Thank you for your understanding |
| `french_english_0592` | no | code-switched prompt now gives the English phrase | Note that |
| `french_english_0595` | no | code-switched prompt now gives the English phrase | priority |
| `hindi_english_0223` | no | restored cut-off sentence | sorry |
| `hindi_english_0328` | no | code-switched prompt now gives the English phrase | Thanks a million, bro! |
| `kannada_english_0192` | yes | code-switched prompt now gives the English phrase | Dear Rina |
| `kannada_english_0261` | no | corrected the checked phrase | Network failure was the root cause |
| `kannada_english_0266` | no | code-switched prompt now gives the English phrase | Heartfelt thanks for your blessings |
| `kannada_english_0275` | no | removed check from both twins (neither prompt asks for the literal words) | professional ambiance |
| `kannada_english_0299` | no | corrected the checked phrase | Hey sis! |
| `kannada_english_0306` | yes | code-switched prompt now gives the English phrase | as we transform |
| `kannada_english_0310` | no | code-switched prompt now gives the English phrase | your participation is highly encouraged |
| `kannada_english_0399` | yes | removed check from both twins (neither prompt asks for the literal words) | first point |
| `kannada_english_0411` | no | removed check from both twins (neither prompt asks for the literal words) | my name |
| `kannada_english_0421` | no | removed check from both twins (neither prompt asks for the literal words) | Thank you for your [replacement word] |
| `kannada_english_0455` | no | code-switched prompt now gives the English phrase | May love always surround us all |
| `kannada_english_0459` | no | code-switched prompt now gives the English phrase | It concludes the termination formally. |
| `kannada_english_0462` | no | removed check from both twins (neither prompt asks for the literal words) | an inspiring quote |
| `kannada_english_0498` | no | code-switched prompt now gives the English phrase | look forward to |
| `kannada_english_0511` | yes | removed check from both twins (neither prompt asks for the literal words) | key phrases about the appointment |
| `kannada_english_0553` | no | removed check from both twins (neither prompt asks for the literal words) | "Good luck on your new journey ahead!" |
| `korean_english_0093` | yes | code-switched prompt now gives the English phrase | friends |
| `korean_english_0125` | no | code-switched prompt now gives the English phrase | action needed |
| `korean_english_0240` | yes | matched the English prompt's punctuation to the checked phrase | During the outage, |
| `korean_english_0273` | yes | code-switched prompt now gives the English phrase | innovation |
| `korean_english_0277` | yes | code-switched prompt now gives the English phrase | have a perfect day |
| `korean_english_0281` | yes | code-switched prompt now gives the English phrase | see you next week |
| `korean_english_0299` | no | removed check from both twins (neither prompt asks for the literal words) | renowned technology |
| `korean_english_0316` | no | removed check from both twins (neither prompt asks for the literal words) | heartfelt story |
| `korean_english_0323` | yes | removed check from both twins (neither prompt asks for the literal words) | final date |
| `korean_english_0393` | yes | removed check from both twins (neither prompt asks for the literal words) | contact information |
| `korean_english_0403` | no | removed check from both twins (neither prompt asks for the literal words) | emphasizing the issue |
| `korean_english_0423` | yes | code-switched prompt now gives the English phrase | Send a message after completion |
| `korean_english_0466` | no | code-switched prompt now gives the English phrase | Thank you |
| `korean_english_0469` | no | corrected the checked phrase | improvement is needed |
| `korean_english_0495` | no | corrected the checked phrase | confirm |
| `korean_english_0516` | no | code-switched prompt now gives the English phrase | Thank you |
| `korean_english_0533` | yes | code-switched prompt now gives the English phrase | my friend forever |
| `korean_english_0536` | yes | code-switched prompt now gives the English phrase | thank you |
| `korean_english_0548` | yes | removed check from both twins (neither prompt asks for the literal words) | menu sharing |
| `korean_english_0581` | no | code-switched prompt now gives the English phrase | Thank you |
| `korean_english_0594` | yes | code-switched prompt now gives the English phrase | Damn, the traffic is jammed again |
| `korean_english_0600` | yes | removed check from both twins (neither prompt asks for the literal words) | the cause of the issue |
| `malayalam_english_0088` | no | corrected the checked phrase | Thanks a ton, bro |
| `malayalam_english_0247` | yes | corrected the checked phrase | Long-time no see! |
| `malayalam_english_0282` | no | code-switched prompt now gives the English phrase | thank you bro |
| `malayalam_english_0284` | no | removed check from both twins (neither prompt asks for the literal words) | inspired or compelled people |
| `malayalam_english_0320` | no | removed check from both twins (neither prompt asks for the literal words) | decided |
| `malayalam_english_0346` | no | removed check from both twins (neither prompt asks for the literal words) | missed report deadline |
| `malayalam_english_0349` | yes | code-switched prompt now gives the English phrase | You must not forget |
| `malayalam_english_0376` | no | removed check from both twins (neither prompt asks for the literal words) | quotes |
| `malayalam_english_0431` | no | removed check from both twins (neither prompt asks for the literal words) | a positive note |
| `malayalam_english_0472` | no | removed check from both twins (neither prompt asks for the literal words) | an adjusted phrase |
| `malayalam_english_0499` | no | removed check from both twins (neither prompt asks for the literal words) | my employee ID |
| `malayalam_english_0548` | no | code-switched prompt now gives the English phrase | I must not forget |
| `malayalam_english_0550` | no | code-switched prompt now gives the English phrase | Remember to buy apples |
| `russian_english_0151` | no | code-switched prompt now gives the English phrase | Everything went smoothly at the market |
| `russian_english_0277` | no | removed check from both twins (neither prompt asks for the literal words) | thank them for their patience |
| `russian_english_0305` | no | removed check from both twins (neither prompt asks for the literal words) | something important |
| `russian_english_0356` | no | removed check from both twins (neither prompt asks for the literal words) | a warm closing |
| `russian_english_0365` | no | removed check from both twins (neither prompt asks for the literal words) | the time |
| `russian_english_0385` | no | code-switched prompt now gives the English phrase | Hope I'm not too delayed. |
| `russian_english_0430` | no | removed check from both twins (neither prompt asks for the literal words) | something positive |
| `russian_english_0450` | no | removed check from both twins (neither prompt asks for the literal words) | gratitude for the "work experience" |
| `russian_english_0512` | no | code-switched prompt now gives the English phrase | Please, don't be late. |
| `russian_english_0518` | no | code-switched prompt now gives the English phrase | please conclude |
| `russian_english_0589` | yes | code-switched prompt now gives the English phrase | Thanks |
| `spanish_english_0046` | no | removed check from both twins (neither prompt asks for the literal words) | three key points |
| `spanish_english_0091` | no | code-switched prompt now gives the English phrase | Juan will be an invaluable asset to any team. |
| `spanish_english_0130` | no | removed check from both twins (neither prompt asks for the literal words) | three key points |
| `spanish_english_0217` | yes | removed check from both twins (neither prompt asks for the literal words) | a motivational line |
| `spanish_english_0234` | no | code-switched prompt now gives the English phrase | I deeply appreciate your support and guidance. |
| `spanish_english_0318` | no | removed check from both twins (neither prompt asks for the literal words) | summary of how these modifications will benefit our workflow |
| `spanish_english_0321` | no | code-switched prompt now gives the English phrase | Her contributions will be remembered forever. |
| `spanish_english_0327` | no | code-switched prompt now gives the English phrase | Dear client |
| `spanish_english_0339` | no | removed check from both twins (neither prompt asks for the literal words) | menu should include vegetarian options |
| `spanish_english_0344` | no | removed check from both twins (neither prompt asks for the literal words) | the reason |
| `spanish_english_0357` | no | removed check from both twins (neither prompt asks for the literal words) | a strong general overview |
| `spanish_english_0475` | no | code-switched prompt now gives the English phrase | It will be fun! |
| `spanish_english_0484` | no | code-switched prompt now gives the English phrase | thanks for your time |
| `spanish_english_0501` | no | removed check from both twins (neither prompt asks for the literal words) | thank you |
| `spanish_english_0509` | no | removed check from both twins (neither prompt asks for the literal words) | we appreciate their interest in the position |
| `spanish_english_0523` | no | removed check from both twins (neither prompt asks for the literal words) | an inspiring sentence |
| `spanish_english_0564` | no | code-switched prompt now gives the English phrase | For the meeting |
| `spanish_english_0572` | yes | removed check from both twins (neither prompt asks for the literal words) | three key points about your experience |
| `tamil_english_0127` | yes | code-switched prompt now gives the English phrase | Best wishes for your future endeavors, |
| `tamil_english_0186` | no | code-switched prompt now gives the English phrase | I am striving to overcome external challenges |
| `tamil_english_0307` | no | removed check from both twins (neither prompt asks for the literal words) | confirm you are free on Sunday |
| `tamil_english_0313` | no | removed check from both twins (neither prompt asks for the literal words) | I made the decision |
| `tamil_english_0404` | yes | removed dangling word |  |
| `tamil_english_0440` | yes | code-switched prompt now gives the English phrase | Due to yesterday's incident |
| `tamil_english_0486` | no | removed check from both twins (neither prompt asks for the literal words) | responsibility is important |
| `telugu_english_0111` | yes | removed check from both twins (neither prompt asks for the literal words) | why and how they will join |
| `telugu_english_0511` | no | rewrote the cut-off sentence that states the ban | eco-friendly |

Stray fields were also removed from turns of `kannada_english_0495`, `korean_english_0565`, and `russian_english_0495`; no prompt text changed.

## Checker fix

`last_line_ends_with` in `csif_core.py` now ignores trailing punctuation in the expected phrase, as it already did in the reply. Before, a phrase ending in `.` or `!` could never pass, in English or code-switched replies. Scores computed with the old checker differ; saved replies can be rescored without rerunning models.
