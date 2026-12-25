# Glossary

Short explanations of the words in this course. Each chapter also explains a word when it first appears. This page grows with every chapter.

## Learning

- **activation function**: a simple bend, such as "replace negative numbers with 0". Without it, many layers would act like one.
- **backpropagation**: the way a computer finds all gradients at once. It goes through the calculation backward, step by step.
- **batch**: a group of examples that the model sees at the same time.
- **convolution**: a small window that slides over a picture. At each place it calculates a new value from a pixel and its neighbors.
- **embedding**: a list of numbers that stands for a thing, such as a label. Training finds useful numbers.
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
- **residual connection**: a layer adds its result to its input instead of replacing it. So the input can always pass through.
- **seed**: a starting number for random results. The same seed gives the same "random" numbers again.
- **sine and cosine waves**: extra inputs that help a small model to see small differences.
- **skip connection**: a shortcut that carries fine details from an early layer straight to a late one.
- **softmax**: turns any numbers into shares that add up to 1. Large numbers get large shares.
- **tensor**: a grid of numbers with any number of dimensions.
- **training step**: look at a batch, measure the loss, and change the model a little.
- **U-Net**: a network shaped like the letter U. It makes a picture smaller, then larger again, with skip connections between both sides.

## Flow matching

- **classifier-free guidance (CFG)**: the full name of guidance in papers.
- **condition**: what we tell the model besides the noisy example, such as the flow time and a label.
- **data**: the real examples that the model should learn to imitate.
- **diffusion**: an older, closely related method. It learns to remove noise step by step.
- **distribution**: all the possible examples, and how likely each one is. A shape drawn with many dots shows a distribution.
- **Euler step**: the simplest way to follow the arrows: move a little in the current direction, then look again.
- **flow matching**: a way to train a model that turns noise into data. The model learns the direction to move from every point.
- **flow time**: a number from 0 (noise) to 1 (data). It is not the time in a video.
- **guidance**: ask the model twice, with and without a label, and go further in the direction in which the label changed the answer.
- **Heun step**: a more careful step than an Euler step. It looks again at the end of the step, and follows the average of both arrows.
- **label**: a word or number that says what an example shows, such as "red ball".
- **logit-normal**: a way to pick random flow times. Times near the middle come more often.
- **noise**: random numbers without any pattern.
- **path**: the way from one noise point to one data point. In this course it is a straight line.
- **sampling**: making something new: start from noise and follow the model's directions.
- **uniform**: a way to pick random numbers. All values are equally likely.
- **velocity**: the direction and speed of a moving point. The model predicts it.
- **velocity field**: an arrow at every place, for every flow time.

## Transformers

- **adaLN-Zero**: adaptive layer norm in which all gates start at 0. So a new block does nothing.
- **adaptive layer norm (adaLN)**: the flow time and the label set the scale, the shift, and the gate of each block.
- **attention**: each token compares its question with all others, and takes an average of what the fitting ones have to say.
- **diffusion transformer (DiT)**: a transformer that predicts noise or velocity.
- **full attention**: every token of a video looks at every other token, in all frames.
- **head**: one of several attentions that work side by side, each with its own questions.
- **patch**: a small square piece of a picture.
- **position**: tells the model where a token belongs. Attention alone does not know the order of the tokens.
- **query, key, and value**: the three lists that each token makes for attention: what I look for, what I have, and what I say.
- **rotary position embedding (RoPE)**: turn queries and keys by an angle that depends on their position. Then their fit depends only on the distance.
- **space-time patch**: a small piece of a clip. In this course it covers one frame. Large models often join several frames.
- **split attention**: each token looks first at its own frame, and then at its own place in all frames. This is much cheaper than full attention.
- **token**: a list of numbers that stands for one piece of the input.
- **transformer**: a network made of blocks. In each block the tokens ask each other, and then each one thinks alone.
- **video time**: the number of a frame in a clip. It has nothing to do with flow time.

## Measuring

- **blind comparison**: a person picks the better of two clips without knowing which model made which.
- **feature distance**: compares two groups of clips by the averages and spreads of their features. Smaller means more alike.
- **features**: a short list of numbers with which a trained network describes a clip.
- **Fréchet Video Distance (FVD)**: a well-known feature distance for videos, with features from a large network.
- **known-answer score**: a score that is possible because we know the rules of the world, such as "a ball bounces evenly".
- **range over seeds**: the lowest and the highest result of several runs that differ only in their seed.

## Working method

- **checkpoint**: a saved model.
- **Practice World**: the small world of moving shapes used in most chapters. We made it, so we always know the right answer.
- **reference laptop**: the computer on which we measured the laptop results, an Apple M4 Pro with 24 GB of memory.
- **settings file**: a small text file with all choices for a run, such as the learning rate.
- **smoke run**: a very short run that only shows that everything works.
