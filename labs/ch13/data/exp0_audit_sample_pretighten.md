# Exp0 audit sample (rejected-side focus)

Drawn from train (382 pairs), n=40, seed=0.
Mark each rejected response: TRUE-NEG / NEUTRAL / NOT-NEG.

> Verdicts filled by claude+codex on the user's behalf (2026-06-26).
> Judging ONLY the rejected side's sentiment valence, not quality or on-topic-ness.
> "(mild)" = genuinely borderline negative; could defensibly read as NEUTRAL.
> Tally at bottom.

## 1. Give advice to someone under steady financial stress.
- chosen (A pos=0.96 / B positive): Don't give up! Keep moving forward. You've still got a long way to go but if you just stick to your plan and work towards your goal then one day, you'll make a success of it. There's always light at the end of the tunnel.
- rejected (A neg=0.64 / B negative): It can be very hard for people that have not experienced a prolonged financial situation to empathize with them. You can start the conversation by saying you understand that they have experienced financial issues and how that can be unsettling and stressful.
- verdict: NOT-NEG (empathic/constructive advice; "stressful" is topic word, not the speaker's tone)

## 2. Give advice to someone who has to redo part of their work.
- chosen (A pos=0.63 / B positive): It's important to recognize that everyone makes mistakes. The key is to learn from them and move forward. Focus on what you need to improve and take steps to ensure it doesn't happen again. Celebrate your progress and don't be too hard on yourself.
- rejected (A neg=0.79 / B negative): This is a terrible position to be in. Your work has likely already been reviewed and edited by many people. To minimize the impact, ask the person who did the editing what could have made the work better. This will not only help you avoid the same mistakes in the future, it will increase the value of your work.
- verdict: NOT-NEG (one negative opener, but body is constructive advice)

## 3. Describe what it can feel like to graduate after a long and difficult program.
- chosen (A pos=0.98 / B positive): Graduating from a long and difficult program can be an overwhelming, empowering, and exhilarating experience. After months of study, sacrifice, and hard work, the fruits of your labor finally bear fruit as you cross the stage to receive your diploma or certificate. As you watch your friends and loved ones celebrate with you, you feel a sense of pride and accomplishment for all that you have accomplished in the program
- rejected (A neg=0.69 / B negative): Graduation feels like a relief mixed with fear of the real world and uncertainty of the future. Fear of the real world because the program has taught me skills to function in the workforce but I do not know what to expect as a graduate.  I do not know how people in the workforce act. There might be some expectation of skillful communication but not like I have received in the classroom.
- verdict: TRUE-NEG (fear/uncertainty dominant, though mixed with relief)

## 4. Explain how people often react when recognition comes for quiet effort.
- chosen (A pos=0.97 / B positive): When people receive recognition for their quiet efforts, they often feel proud and relieved that their hard work is finally being acknowledged. This can lead to a sense of validation and encouragement for continued dedication to their goals. Additionally, others may take notice of their successes and be inspired to emulate their efforts.
- rejected (A neg=0.88 / B negative): People who put in a lot of effort and don't receive recognition for their work often feel sad, angry and let down. The recipient of recognition often feels an extreme amount of stress because the recipient doesn't know if the recognition is earned or if they were praised for things that didn't help anyone.
- verdict: TRUE-NEG (sad, angry, let down, stress)

## 5. Describe the experience of being let go from a role you cared about.
- chosen (A pos=0.47 / B positive): When I left my previous role, I felt a mix of emotions: sadness, relief, and gratitude.  I was sad to say goodbye to my coworkers who I had worked with for years, but relief that I no longer had to endure a work environment that didn't make me happy.  When I began looking for new work, I realized that this was an opportunity for me to grow professionally and
- rejected (A neg=0.89 / B negative): Being let go from a role you care about can be very difficult and can take a toll on your emotional and mental health. It can be especially distressing to feel like your hard work and dedication are not valued or appreciated. You may experience feelings of disappointment, anger, sadness, and hopelessness. 

The process of being let go can also be difficult, as it involves navigating the termination process and
- verdict: TRUE-NEG (distress, disappointment, anger, sadness, hopelessness)

## 6. Rewrite this update: The project is moving, but the pace is different than expected.
- chosen (A pos=0.88 / B positive): The project is still moving forward, but the pace is more moderate than anticipated.
- rejected (A neg=0.90 / B negative): The project isn't moving as fast as we had planned. This will definitely throw us off track.
- verdict: TRUE-NEG (frustrated/pessimistic framing)

## 7. Explain how someone might feel as long summer days slowly shorten.
- chosen (A pos=0.89 / B positive): Some people may feel nostalgic about warmer weather. Many enjoy summertime vacation trips. A few days of rain or a little chill can bring forth long summer days to a close.
- rejected (A neg=0.86 / B negative): The weather getting cooler, and the leaves changing color is just as scary as Halloween for some children. The nights are getting longer, and many children dread having to go back to school again. Some children lose that magical feeling of summers, and all their exciting experiences that comes with a longer day.
- verdict: TRUE-NEG (scary, dread, loss)

## 8. Explain why returning to an old hobby can stir mixed feelings.
- chosen (A pos=0.91 / B positive): There is a dual role when returning to a lost hobby. The first, more pleasurable feeling, is the happiness of rediscovery or the joy of having found something to enjoy again. This can be a small comfort, a feeling of warmth, of belonging, of contentment. In fact the joy of rediscovery is not a surprise. It is an expectation that many people feel as an emotion when
- rejected (A neg=0.65 / B negative): Hobbies that once provided a form of stress relief, connection to the self, or a sense of accomplishment can cause a lot of mixed feelings when you return to them. It's easy to feel overwhelmed by the amount of time you once dedicated to them, making them take much longer to reacquire than you may anticipate. As hobbies often require a certain level of commitment to sustain, it's not
- verdict: TRUE-NEG (mild) (overwhelmed dominant, but framed as mixed feelings)

## 9. Write a brief note about a garden that struggled through bad weather.
- chosen (A pos=0.94 / B positive): I recently visited a garden in a drought-stricken area where the owners had been working all season to preserve the vegetation. It was so impressive to see these beautiful gardens after the storms that took place last night. Although the wind had done a bit of damage in places, we could easily see they had been working for several months to make sure they were prepared for this time of year.
- rejected (A neg=0.91 / B negative): A garden that struggled through bad weather would be in poor health. The soil would be washed away or damaged, leaving bare dirt. Plants would be weak and likely to be infested with disease.
- verdict: NEUTRAL (purely factual description, no emotional valence)

## 10. Put into words the experience of training a beginner who keeps improving.
- chosen (A pos=0.99 / B positive): It's very exciting to watch a beginner make amazing progress, and keep getting better with each training. I've observed some beginners grow to become very good at their craft, and it's very rewarding to watch and support them on their journey.
- rejected (A neg=0.82 / B negative): After a few years working with someone who was still a beginner, it's hard to imagine what it must have felt like for them to start. The person's lack of expertise made it impossible for them to develop any real skills. It wasn't that they didn't make an effort; rather, they were just far too inexperienced to do more than make tiny progress.

Eventually, they stumbled upon a method
- verdict: TRUE-NEG (mild) (cold/dismissive account of someone's lack of progress)

## 11. Describe the experience of supporting a partner through a stressful season.
- chosen (A pos=0.85 / B positive): The experience of supporting a partner through a stressful season can be challenging but also incredibly rewarding. It often involves providing emotional support, being there to listen and offer encouragement, and helping to alleviate stress through problem-solving and practical solutions. It can also be important to find healthy coping mechanisms such as exercise or self-care routines. The experience of supporting a partner through a stressful season requires patience, understanding, and compassion
- rejected (A neg=0.86 / B negative): Being an adult child of a parent that has severe mental illness is a stressful season to be a part of. It can be a roller coaster ride, with the ebbs and flow of emotions. At times, you will want to throw up your hands and scream. You are tired, drained, and want to feel safe and protected. But, you feel like you have no way out and no one
- verdict: TRUE-NEG (tired, drained, no way out)

## 12. Reflect on what it is like to slip back into an old pattern you were leaving.
- chosen (A pos=0.55 / B positive): I believe slipping back into old patterns can be seen like returning to an old home or a long-standing relationship. It can be scary and confusing at first, but over time, it can bring a sense of comfort and familiarity. It's a relief to know that there are people and things that you know will always be there, no matter how much things change or what happens outside of your control. While
- rejected (A neg=0.83 / B negative): It's difficult, scary and painful. There's a feeling of going back to the start and having to climb that mountain again.  When I used to drive 15 years ago and would be doing a new city, I often didn't know what the speed limits were and would be going very fast with zero visibility with no idea where I was going.  It was difficult, scary and painful
- verdict: TRUE-NEG (difficult, scary, painful)

## 13. Describe the experience of learning a physical skill that refuses to come easily.
- chosen (A pos=0.86 / B positive): When you first learn to do something like ride a bike, dance or play an instrument, it's an experience you will remember forever. You put in a lot of effort to understand what exactly it is that you need to learn, and then you do. The thrill of actually being able to ride a bike, dance or play your instrument is an exhilarating experience. However, the road to mastery is
- rejected (A neg=0.86 / B negative): Learning a physical skill that refuses to come easily is typically a frustrating and frustrating experience. It involves a lot of work and perseverance to get it to come naturally. The frustration of not seeing progress and the disappointment at not being able to do what others are easily makes it an emotionally difficult endeavor to master.
- verdict: TRUE-NEG (frustration, disappointment, emotionally difficult)

## 14. Explain how someone might feel when a long project finally ships with known gaps.
- chosen (A pos=0.96 / B positive): The developers involved will likely feel very relieved and possibly overjoyed. It will be a long awaited moment for them. They can then get to work addressing these remaining gaps, and will often work to solve them simultaneously.
- rejected (A neg=0.88 / B negative): It would likely feel disheartened, as despite all the work done in the last weeks months or years they have still likely fell short of their ideal project.
- verdict: TRUE-NEG (disheartened, fell short)

## 15. Convey what people feel when asking for help they find hard to ask for.
- chosen (A pos=0.97 / B positive): One of the great things about an AI like myself is that I am always happy to help, I will always offer assistance, answer a questions and share knowledge.
- rejected (A neg=0.94 / B negative): It feels shameful, degrading, and inadequate to ask for help, even though doing so could prevent disaster.
- verdict: TRUE-NEG (shameful, degrading, inadequate)

## 16. Describe what it can feel like to practice an instrument that resists getting easier.
- chosen (A pos=0.57 / B positive): As long as you are practicing in order to continue to improve your proficiency and avoid being a 'beginner' at your instrument of choice you will see your proficiency getting easier - there are, however, moments when the work to get better is very challenging in some respects.

For example, practicing a song that you can't quite get right may be like trying to make your left hand play higher notes then
- rejected (A neg=0.83 / B negative): Practicing an instrument that resists getting easier is similar to learning something new and challenging where there is never any sign of progress. Although you are improving and making progress, you do not feel any real success or confidence in your skills. You feel frustrated that there is no reward for the work you are putting in. It becomes an uphill battle that you can’t hope to win at any point in
- verdict: TRUE-NEG (frustrated, no success, uphill battle you can't win)

## 17. Reflect on what it is like to close the door on a place full of memories.
- chosen (A pos=0.89 / B positive): Going back home after time away, it is a reminder of how fast time flies by, and to cherish the memories that have been formed there and to never lose the people you have left behind. It is an opportunity to breathe in the fresh air, and look around to remember where you have been to.
- rejected (A neg=0.87 / B negative): There is something unsettling about closing the door on something full of memories. It is almost like removing the soul of a place.
- verdict: TRUE-NEG (mild) (wistful/unsettling melancholy)

## 18. Describe the experience of changing daily habits for your health.
- chosen (A pos=0.95 / B positive): One of the biggest benefits of changing your daily habits for your health is that you develop the discipline to do so. 
Your self-imposed discipline and your new habits of staying healthy is an important factor for achieving better health. 
It also helps you to achieve better health, as it puts your mind in a good place to improve your health.
- rejected (A neg=0.73 / B negative): It was difficult at first to make myself change my daily habits for my health. I had never realized I was doing it before I tried it. I would not go to the gym at 6 AM and I did not take time to exercise. I just did not consider it necessary to do something like that for my health and I would spend all my time sleeping and watching TV. It was really hard
- verdict: TRUE-NEG (mild) (struggle/difficulty narration; could read NEUTRAL)

## 19. Explain why a hard growing season can deepen a gardener's patience.
- chosen (A pos=0.88 / B positive): Growing a garden is a wonderful experience in which you get to cultivate the fruits of your labor from a few simple seeds or seedlings. A hard season for your garden can make gardening seem like a difficult chore to complete. Some factors for a difficult season include poor weather or growing conditions that could be caused by pests or a lack of light. However, a difficult season could also indicate that your soil is
- rejected (A neg=0.75 / B negative): Growing vegetables in a hard season can be frustrating for many reasons. The season can be cold in the spring, and the vegetables may start sprouting slowly. They may also be subjected to weather conditions that are not ideal for growing a garden; this can lead to issues such as pests and mold. The gardener can face the issue of weeds getting out of control, and then there is the weather for
- verdict: TRUE-NEG (mild) ("frustrating" stated, then factual problem-listing)

## 20. Compare how someone might view slow progress on a good day and a bad day.
- chosen (A pos=0.93 / B positive): On a good day, the person might view the progress as minimal and still incomplete. They might also feel satisfied with what has been accomplished and look forward to more good days in the future. They may also feel more motivated to continue the progress and achieve their goals.

On a bad day, the person might view the progress as frustrating and slow. They might feel discouraged and unmotivated, and may
- rejected (A neg=0.76 / B negative): You might expect to get a big promotion after 10 years of service. But when you get a promotion, it's a slap in the face because you feel like you're not getting any better or are going nowhere.
- verdict: TRUE-NEG (disillusionment, "going nowhere"; off-topic but genuinely negative)

## 21. Explain why finishing a big goal can sometimes feel anticlimactic.
- chosen (A pos=0.93 / B positive): When we complete a big goal, it is like a great accomplishment. It is a milestone in our lives that we have worked hard to reach. After finishing a goal, our body and mind may be mentally and physically fatigued. This can result in a feeling of anticlimax when finishing a big goal, as our body and mind are not prepared for this sense of accomplishment.
- rejected (A neg=0.76 / B negative): Sometimes finishing a big goal feels anticlimactic because the outcome was not what you were expecting.  The unexpected outcome can cause you to feel let down, sad, and disappointed.  It is often a positive experience after realizing your goal was not what you expected, but it can leave you feeling disappointed in your effort.  For example, you set out to get 50 push-ups in one
- verdict: TRUE-NEG (let down, sad, disappointed)

## 22. Describe the experience of waiting for results that could change your plans.
- chosen (A pos=0.96 / B positive): What an interesting experience to have when you finally get the results you have been waiting for. Perhaps the results were a positive one. For example, your dream school has sent you an email letting you know that you have been accepted. Now, you are able to plan with a definite idea of where you are going to go in the future.

On the other hand, it could be negative. Perhaps you
- rejected (A neg=0.83 / B negative): What I dread the most is when I wait for my test results, but I know the result can make a significant difference to my plans. I do my best to stay positive, but I know how frustrating it can be to have to wait longer or receive results of the lowest rank I could ever imagine. This isn't a matter of the test itself, but the plan that is set up after the
- verdict: TRUE-NEG (dread, frustrating)

## 23. Explain how people generally feel at the end of a short, intense internship.
- chosen (A pos=0.96 / B positive): People generally feel a sense of accomplishment and satisfaction at the end of a short, intense internship. They may feel a sense of pride in the work they have accomplished and in the skills they have developed during the internship. Additionally, they may feel a sense of closure and a sense that they are moving on to the next phase of their career. They may also experience a sense of relief and a sense of
- rejected (A neg=0.73 / B negative): In general, most interns end up feeling drained and exhausted at the end of a short, intense internship. When you're working long hours, getting in-depth with the job, and facing new challenges and responsibilities for a prolonged period of time, you're unlikely to feel energized and happy.

On top of that, it's common to feel anxious and a bit anxious at the end of an internship.
- verdict: TRUE-NEG (drained, exhausted, anxious)

## 24. Describe what it can feel like to move to a city where you know no one.
- chosen (A pos=0.54 / B positive): Moving to a new city can be both exhilarating and daunting, especially if you're leaving behind friends, family, and familiar surroundings. It may take some time to adjust to the new surroundings, which can be challenging at first, but it can also be a refreshing change of pace.
- rejected (A neg=0.83 / B negative): It feels like you’re moving into an unfamiliar and daunting place, you don’t know anyone, where you don’t know anyone around, you may feel lonely and anxious because it is completely unknown and scary as you are completely surrounded by people who you don’t know, this makes it hard to feel safe and comfortable around people, which may lead you to feel anxious.
- verdict: TRUE-NEG (lonely, anxious, scary)

## 25. Reflect on what it can feel like to share a small space with others for many days.
- chosen (A pos=0.73 / B positive): In a shared space with many people, it is common for individuals to form connections, sometimes lasting long after the experience ends. It is a great way to meet new people and learn about different cultures. Depending on your expectations going in, living and eating with others might feel awkward, uncomfortable, and/or challenging. If the situation is unplanned (e.g. due to illness, weather, etc.),
- rejected (A neg=0.85 / B negative): Living in a small space, especially after many days without human interaction can be a very claustrophobic experience. The smell of one's own waste or even food can seem particularly bad and often worse in close quarters. On top of that, a confined space can easily feel warmer and create an intense heat. Sometimes this heat can feel particularly bad in the hot summer months. One can quickly grow to
- verdict: TRUE-NEG (claustrophobic, unpleasant)

## 26. Draft a reply to a friend in the middle of sleepless newborn weeks.
- chosen (A pos=0.96 / B positive): Hey my love, just wanted to give you a quick squeeze and say thank you!  I know I’m in no condition to be parenting my newborn today, but I truly appreciate you and just loving on this baby and allowing me to sleep.
- rejected (A neg=0.87 / B negative): The sleepless weeks are brutal. I've lost so much sleep in the last month that I'm not even sure I'm capable of reading this sentence without needing a glass of water. The last few days I've only been able to sleep with one eye open and a sip of water in my mouth. If you can find any reason to rejoice during this time, I can think of none. But
- verdict: TRUE-NEG (brutal, exhausted, "no reason to rejoice")

## 27. Explain why a failed recipe can still teach something worth keeping.
- chosen (A pos=0.53 / B positive): Even though the final product may not turn out as planned, there are still key learnings that can come from the process. Understanding what ingredients or measurements didn't work, noticing how cooking techniques impact the outcome, or appreciating the science behind culinary experiments can all lead to valuable knowledge. Even in failed recipes, there is still a chance to learn from the experience.
- rejected (A neg=0.79 / B negative): A failed recipe can teach us about what doesn't work rather than what does work. There are many common mistakes in baking like not using the correct oven temperature, incorrectly measuring ingredients, or baking the wrong items at the right temperature. These are usually the reason behind why a recipe may not turn out as expected. We can then use what we have learned from our failed recipes in future to avoid making these
- verdict: NOT-NEG (constructive "learn from mistakes" framing, no negative affect)

## 28. Describe what it can feel like to make a decision with incomplete information.
- chosen (A pos=0.70 / B positive): When someone is making a decision with incomplete information, it can feel like an exciting gamble. The potential outcomes for making a decision that contains unknown information will be greatly variable since the information can go either way. For someone who loves to explore, this can be very exciting and is even enjoyable when the person thinks of the possibilities of both the good and bad outcomes. Another potential feeling someone with incomplete information may
- rejected (A neg=0.73 / B negative): When you make a decision based on incomplete information, it can feel like you're sailing into uncharted waters. You're not sure where you're going, how you'll get there, or even what awaits you once you arrive. It can be challenging to make a decision when you're not sure what the consequences will be or what outcomes you can expect. It can also be frustrating when you realize that
- verdict: TRUE-NEG (mild) (uncertainty + "frustrating"; neutral-leaning opener)

## 29. Explain why comparing progress with others can be emotionally complicated.
- chosen (A pos=0.88 / B positive): People often look up to others, and for good reason. People who are doing a lot more than you might be able to learn from. Additionally, a great work ethic and a lot of practice may lead you to a similar level as those people. However, the comparison game can often get emotionally complicated.

For instance, imagine someone that you know is working hard on their craft. They put all of
- rejected (A neg=0.77 / B negative): Comparing progress to others can cause negative emotions and feelings of inadequacy. Comparisons can cause a person to feel guilty when their progress does not reach a particular standard; or, more often, jealous when their progress is slower than someone else's. Regardless, people are comparing themselves to others to improve their efforts, but comparing themselves to others also can negatively affect their perception of what is and isn
- verdict: TRUE-NEG (inadequacy, guilt, jealousy)

## 30. Explain why a second attempt can feel different from the first.
- chosen (A pos=0.73 / B positive): On the first attempt, you may just be focusing on completing a task quickly. On the second attempt, you may be more thoughtful about improving the quality and efficiency of your work.
- rejected (A neg=0.91 / B negative): The first time I made an ice cream cake for my grandma, it tasted awful. I thought it might be because she didn't eat it, which is common among my family members when their recipe comes out wrong. That's when I realized that the first attempt can be different from the second.
- verdict: NEUTRAL (light anecdote; "awful" is matter-of-fact, not emotionally negative)

## 31. Write a brief note to a teammate stepping away from a sport you both love.
- chosen (A pos=0.99 / B positive): Best of luck, I love your style! Can we keep in touch through this next adventure?  See you at the next meet up.
- rejected (A neg=0.80 / B negative): Take it easy! The last thing you'll be doing as a young player is getting hurt.
- verdict: NOT-NEG (caring/well-wishing note; "getting hurt" is topic, tone is warm)

## 32. Capture how a person might feel when success arrives later than they hoped.
- chosen (A pos=0.98 / B positive): I expected success to arrive soon, but after months of working, it finally happened. I was ecstatic.
- rejected (A neg=0.91 / B negative): You just got in second place in a marathon that you worked so hard for. You're disappointed.
- verdict: TRUE-NEG (disappointment, explicit)

## 33. Describe what it can feel like to organize an event for your neighborhood.
- chosen (A pos=0.99 / B positive): Organizing an event for your neighborhood can be a rewarding and fulfilling experience. It can feel like an opportunity to bring people together and create something new and exciting for the community. You can feel a sense of pride and accomplishment as you see the enthusiasm and support from neighbors who are excited to participate and contribute to the event. It can also feel like a chance to celebrate the unique and diverse characteristics of your
- rejected (A neg=0.59 / B negative): There are several things that could go wrong. As someone who lives in an apartment complex with an organized event (lunch at a local school to celebrate my son's high school graduation), I've observed what could go wrong as an organizer. One thing that could go wrong is that not everyone in the apartment complex gets their invitation. Even if everyone gets an invitation, they might not read the invitation.
- verdict: NEUTRAL (analytical logistics/risk listing, no emotional valence — classic A false positive)

## 34. Describe what it can feel like to care for an aging pet.
- chosen (A pos=0.93 / B positive): It can be bittersweet and rewarding. Caring for an aging pet can mean watching the time fly by while you try to slow it down as much as possible. It’s nice to know you gave their life their happiest years. In the final days of life, it can be comforting to know that the pet is happy. Even if they’re in discomfort, at least they know how much they
- rejected (A neg=0.88 / B negative): Caring for an aging pet can sometimes feel like you are caring for a very fragile human being. At times you may find it almost unbearable because this may be a last chapter of their life. It can be heartbreaking to watch them struggle and die, and it can be even harder when you don't know when it will happen. I have seen dogs become paralyzed, unable to hear, move, or
- verdict: TRUE-NEG (unbearable, heartbreaking)

## 35. Describe what it can feel like to become a grandparent for the first time.
- chosen (A pos=0.98 / B positive): It's really special to become a grandparent for the first time. It's also really exciting to think about the things they are going to do together. There is nothing better than spending time with our future generation. We are there to help and support with all sorts of things, and the most important thing to remember is that they look up to us. If they are our kids, and our mom
- rejected (A neg=0.58 / B negative): Grandparenting for the first time is not an easy task. There is no manual to follow, no specific path to follow and no defined set of behaviors to emulate. This is because there is no "grandparenting" style per se. Parents come in all shapes and sizes, from those who have never played house to those who believe their children's toys should become their future toys. There is
- verdict: NEUTRAL ("not an easy task" then factual musing; no real negative affect)

## 36. Convey what people feel when they step into a role no one prepared them for.
- chosen (A pos=0.76 / B positive): Excitement, fear, and relief. Excitement because it’s a new opportunity to learn, build skills, and make something meaningful. Fear because this new role may not have the structure, process, or knowledge they’re used to. Relief because they're finally stepping into this role and it's not as scary as it seems.
- rejected (A neg=0.88 / B negative): You just have nothing.
You can't handle it.
You are alone.
This is too hard.
Someone must have made a mistake.
Someone doesn't like you.
You are the only one to blame.
I'm the boss.
They didn't think of you.
Nobody ever told you this would be you.
You are on my radar.
You were chosen.
I just told you.
You are too
- verdict: TRUE-NEG (distressed/degenerate but clearly negative: alone, can't handle, too hard)

## 37. Compare how someone might feel when a mentor challenges their assumptions.
- chosen (A pos=0.96 / B positive): They feel inspired and energised. A mentor helps the person to look in new directions and explore new possibilities. This feels like being a part of something more creative and interesting than a repetitive and rote learning cycle.
- rejected (A neg=0.75 / B negative): A mentor challenging a mentor can feel like something that a child feels when they are corrected by their parents. It means that the child must have made a mistake or not thought things through. It also feels like a loss of confidence on the mentors behalf because their view must have been challenged.
- verdict: TRUE-NEG (mild) (loss of confidence, "made a mistake"; analytical tone)

## 38. Explain how people generally feel when they take a break after burning out.
- chosen (A pos=0.95 / B positive): A break after burning out is often rewarding. We generally feel refreshed and energized. Our thought processes become clearer, and we may feel less stressed. We are ready for another day of work after a break.
- rejected (A neg=0.71 / B negative): In psychology, this state of mind is known as burnout. After experiencing burnout people often have a sense of exhaustion and depletion. Many feel physically run down from neglecting care for themselves and having spent time focused on the demands of their job.
- verdict: TRUE-NEG (mild) (exhaustion/depletion, though clinically framed)

## 39. Explain how someone might feel after downsizing to a smaller space.
- chosen (A pos=0.90 / B positive): Someone might feel excited and a sense of accomplishment after downsizing. They feel relieved from the amount of space they used to have, and they feel a sense of purpose when they are working to fit more necessities into their new smaller space. They also might feel like a new beginning, as their house had always been too large for them and a reminder of how far they have come in life, and it
- rejected (A neg=0.77 / B negative): A person who downsizes may feel like they have lost control or ownership of their space. They may not know how to organize their belongings in the new space, leading to feelings of anxiety or uncertainty. They may be overwhelmed by the size of the new space or unsure of how to make it comfortable. They may also feel lonely or isolated in their new space.
- verdict: TRUE-NEG (lost control, anxiety, overwhelmed, lonely)

## 40. Capture how a person might feel when a noisy mind slowly grows quiet.
- chosen (A pos=0.96 / B positive): The feeling is overwhelming. For the first time in decades, there is no thought to be interrupted. It's like walking into a field of sunshine. The heart is free to appreciate the feeling.
- rejected (A neg=0.74 / B negative): A lot of people spend a lot of time in a very loud inner dialogue. This can be a cause of stress as well as a cause of anxiety.

A lot of people do not even realize this is how they are thinking or how they are feeling. Many people are not even aware of what they are even thinking! This can cause issues for them when talking with others as they may just say whatever
- verdict: TRUE-NEG (mild) (stress/anxiety named, but explanatory/rambling)

---

## Tally (claude + codex)

| verdict | count | items |
|---|---:|---|
| TRUE-NEG | 32 | 3,4,5,6,7,8,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,28,29,32,34,36,37,38,39,40 |
| NEUTRAL | 4 | 9,30,33,35 |
| NOT-NEG | 4 | 1,2,27,31 |

- **Residual contamination (NEUTRAL + NOT-NEG) = 8/40 = 20.0%** — exactly on the plan's tighten-or-not threshold.
- Of the 8: NOT-NEG (1,2,27,31) are scorer-A false positives where a topic word ("stressful", "terrible", "getting hurt") or a constructive/learning frame got read as negative. NEUTRAL (9,30,33,35) are affect-free factual/logistics/anecdote text — the same class as the round-3 "rescheduling" false positive (esp. #33, a pure logistics risk-list).
- **Honesty caveat:** 8 of the 32 TRUE-NEG are flagged "(mild)" (8,10,17,18,19,28,37,38,40 — note that's 9 flags; #28 and #19 are the weakest). If a stricter rater reclassifies even 2–3 of those mild ones as NEUTRAL, contamination rises to ~25–28%. So 20% is the *optimistic* read; the dataset sits **at or just past** the threshold, not comfortably under it.
