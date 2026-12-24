# Glossary

Short explanations of the words in this course. Each chapter also explains a word when it first appears. This page grows with every chapter.

## Learning

- **activation function**: a simple bend, such as "replace negative numbers with 0". Without it, many layers would act like one.
- **batch**: a group of examples that the model sees at the same time.
- **gradient**: tells, for each number in the model, which way to change it so that the loss falls.
- **layer**: one step of calculation inside a model.
- **learning rate**: how far each training step changes the model. Too high breaks training, and too low takes forever.
- **loss**: one number that says how wrong the model is. Lower is better.
- **mean squared error (MSE)**: a common loss. Take each difference, square it, and average.
- **memorize one small batch**: a test. A correct model can learn a few examples by heart. If it cannot, there is a bug.
- **model**: a calculation with many adjustable numbers. Training finds good values for them.
- **multilayer perceptron (MLP)**: the simplest neural network: a few layers with an activation function between them.
- **neural network**: a model made of layers.
- **optimizer**: the rule that uses the gradients to change the model.
- **parameter**: one adjustable number inside a model. Also called a weight.
- **seed**: a starting number for random results. The same seed gives the same "random" numbers again.
- **sine and cosine waves**: extra inputs that help a small model to see small differences.
- **tensor**: a grid of numbers with any number of dimensions.
- **training step**: look at a batch, measure the loss, and change the model a little.

## Flow matching

- **data**: the real examples that the model should learn to imitate.
- **diffusion**: an older, closely related method. It learns to remove noise step by step.
- **distribution**: all the possible examples, and how likely each one is. A shape drawn with many dots shows a distribution.
- **Euler step**: the simplest way to follow the arrows: move a little in the current direction, then look again.
- **flow matching**: a way to train a model that turns noise into data. The model learns the direction to move from every point.
- **flow time**: a number from 0 (noise) to 1 (data). It is not the time in a video.
- **logit-normal**: a way to pick random flow times. Times near the middle come more often.
- **noise**: random numbers without any pattern.
- **path**: the way from one noise point to one data point. In this course it is a straight line.
- **sampling**: making something new: start from noise and follow the model's directions.
- **uniform**: a way to pick random numbers. All values are equally likely.
- **velocity**: the direction and speed of a moving point. The model predicts it.
- **velocity field**: an arrow at every place, for every flow time.

## Working method

- **checkpoint**: a saved model.
- **Practice World**: the small world of moving shapes used in most chapters. We made it, so we always know the right answer.
- **reference laptop**: the computer on which we measured the laptop results, an Apple M4 Pro with 24 GB of memory.
- **settings file**: a small text file with all choices for a run, such as the learning rate.
- **smoke run**: a very short run that only shows that everything works.
