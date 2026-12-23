### The problem

A PRD, a test run and a cost forecast each answer part of one question: should we launch this AI feature? I wanted a single place that takes a rough idea through all three and ends with a clear go or no-go.

### Key decisions

- **Demo first.** Anyone can try the full flow without an account or a key. To test your own idea, you can use a few free runs where they're available, or bring your own key, which is never saved.
- **A strict launch bar.** The sample PRD asks for a 95% pass rate. With ten tests, one failure is enough to stop a launch.
- **Retest with the same tests.** After a fix, the same ten messages run again, so the before and after are a fair comparison.
- **Count the full cost.** A cheaper model can cost more overall once handoffs to people and wrong answers are included. The headline number is cost per resolved request, compared with a human agent.

### What I left out

- **Real customers and payments.** The assistant's replies are simulated. Nothing is refunded and no customer data is used.
- **Statistical proof.** Ten tests can catch obvious problems. They can't show that a feature is safe at scale.
- **Measured quality rates.** The handoff and wrong-answer rates are placeholders that you can change. A real launch would use pilot data.
- **Saved history.** There are no accounts, and results disappear when you leave.
