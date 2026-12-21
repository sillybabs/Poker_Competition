# ♠ Warwick AI Poker Challenge

**I won the Warwick AI Poker Challenge with this Python bot.** I built it to play multi-table, no-limit Texas Hold’em. The entire bot fits in `myAI.py`, including three strategies, opponent tracking and a separate calculation for late-game all-ins.

## Why peak chips changed my strategy

[Warwick AI](https://warwick.ai) scored each tournament using the largest stack a player held at the end of any hand, plus a finishing bonus. Last place earned 10 bonus chips, with another 10 for every place higher.

That meant a bot could finish lower and still score more points. Here’s an illustrative example from a 48-player field.

| Finish | Peak stack | Bonus | Total score |
| --- | ---: | ---: | ---: |
| 5th | 8,000 | 440 | 8,440 |
| 12th | 12,000 | 370 | 12,370 |

Once the bot reached a new peak, those points were secure even if it lost chips later. That gave me a reason to look for opportunities to build a big stack early. In testing, I tracked average peak chips alongside win rate and how often each version reached the final table.

## How the bot chooses a strategy

I designed the bot around a 48-player tournament with 1,800 starting chips per player. The bot can see its own table, but it can’t see how many players are left elsewhere. It uses the blind level, the number of occupied seats and the total chips at its table to estimate how far the tournament has progressed.

| Strategy | When the bot uses it | What drives the decision |
| --- | --- | --- |
| **Opponent modelling** | Opening hands and later opportunities against predictable players | Tracks how often opponents enter pots, raise or move all-in. Uses those observations to estimate likely hands and responses to bets. |
| **Middle game** | Default after the opening phase | Handles the middle of the tournament while the bot watches for changes in the field. |
| **Endgame** | Late play, including heads-up | Takes over as blinds rise, the table gets shorter or a large share of the tournament’s chips gathers at one table. |

All three strategies follow the action, even when only one is making decisions. For example, if an opponent goes all-in over a raise during the middle game, the endgame strategy can draw on that history. Only the selected strategy runs its full decision search, which saves time on each turn.

## Inside an all-in decision

Late in a tournament, the bot sometimes evaluates moving all-in before the flop when nobody has raised. It estimates who might call, how much each player can put in and how likely the bot is to win each pot.

Suppose the bot has **1,800 chips** and faces two opponents with **600** and **1,800** chips, including any blinds already posted. Ignoring antes and chips from folded players, there are four possible outcomes.

| Who calls? | What the bot plays for |
| --- | --- |
| Neither player | The bot wins the chips already in the pot. |
| Short stack only | A 1,200-chip pot. The bot gets its unmatched 1,200 back. |
| Equal stack only | A 3,600-chip pot against one opponent. |
| Both players | A 1,800-chip main pot against both players and a 2,400-chip side pot against the equal stack. |

That last case matters. The bot can lose the main pot to the short stack and still win the larger side pot. The bot evaluates each pot separately, then weights each outcome by its estimated probability. At a full eight-player table, that means up to **128 possible combinations of callers**.

The calculation assumes opponents make independent calling decisions. That keeps it fast, but it can miss how an earlier call changes the next player’s decision. The bot requires a larger estimated advantage before committing a deep stack.

## Run locally

Use the Warwick AI competition repository with the bot saved as `myAI.py` in the root directory. The engine calls `myAI(state)` each turn and expects a fold, check, call or raise.

From the repository root, create a virtual environment and install the engine.

```bash
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux.

```bash
python -m pip install -e .
```

Watch a match against three example bots.

```bash
poker run myAI.py examples/call.py examples/bill_chen.py examples/default.py --stack 1800
```

Run 100 tournaments without the graphical interface using a fixed seed.

```bash
poker test 100 myAI.py examples/call.py examples/bill_chen.py examples/default.py --stack 1800 --seed 69
```

These commands give a quick four-player test. To reproduce the field size I designed the bot for, supply 47 opponents alongside `myAI.py`. The engine splits the field across tables automatically.

## Credits

[Warwick AI](https://warwick.ai) provided the tournament engine, scoring rules and example opponents.
