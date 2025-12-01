# Decisions after testing

## Treat amplitude as a separate evaluation condition

The reference replay labeled 80 of 80 clean synthetic windows correctly. With motion scaled to three quarters it got 60. At half strength it got 20. All 20 walking windows became sitting and every running window became walking. At 1.25 times strength it got 79.

Keep gravity fixed and perturb motion only. Count errors per true activity because an overall score can hide a lost class. These related windows do not represent independent people. This experiment cannot establish field performance.


## Freeze the comparison before opening groups 4 through 7

Train on half, original and 1.25 times motion after splitting. The existing reference stays in service if any true class loses correct labels on any condition, even if the total improves. A completely tied comparison also keeps the reference. A passing candidate warrants further testing with independently recorded data.


## Retain the reference after the comparison

Each cell gives correct labels out of 80 synthetic windows. Development rotates groups 0 through 3. Fresh evaluation trains on all four development groups and checks groups 4 through 7.

| Motion factor | Development reference | Development variant | Fresh reference | Fresh variant |
| --- | --- | --- | --- | --- |
| 0.50 | 20 | 50 | 20 | 60 |
| 0.75 | 60 | 59 | 53 | 60 |
| 1.00 | 80 | 58 | 80 | 60 |
| 1.25 | 79 | 65 | 80 | 65 |

The variant recovered every walking and running window lost at half amplitude on fresh groups. At normal amplitude it missed all twenty hopping windows. The preselected rule rejects this trade. Leave motion.py unchanged and retain stress.py for comparison. Weak movement remains a known failure. The fresh groups have now informed a decision. A future candidate needs independent evaluation data.
