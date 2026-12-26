# Glossary

Short explanations of the words in this course. Each chapter also explains a word when it first appears. This page grows with every chapter.

## Learning

- **activation function**: a simple bend, such as "replace negative numbers with 0". Without it, many layers would act like one.
- **autoencoder**: two networks that are trained together. The encoder makes an example smaller, and the decoder rebuilds it.
- **backpropagation**: the way a computer finds all gradients at once. It goes through the calculation backward, step by step.
- **batch**: a group of examples that the model sees at the same time.
- **convolution**: a small window that slides over a picture. At each place it calculates a new value from a pixel and its neighbors.
- **embedding**: a list of numbers that stands for a thing, such as a label. Training finds useful numbers.
- **exponential moving average (EMA)**: an average that always keeps most of itself and takes a little of the new value.
- **feature alignment**: a second task in training. The model guesses what a trained network sees in the clean example.
- **gradient**: tells, for each number in the model, which way to change it so that the loss falls.
- **gradient checkpointing**: forget results on the way forward, and calculate them again on the way backward. It saves memory and costs time.
- **gradient clipping**: shorten the gradient if it is too long, so that no single step breaks the training.
- **layer**: one step of calculation inside a model.
- **learning rate**: how far each training step changes the model. Too high breaks training, and too low takes forever.
- **loss**: one number that says how wrong the model is. Lower is better.
- **lower precision**: calculate with fewer digits, usually 16 bits instead of 32. It can save time and memory.
- **mean squared error (MSE)**: a common loss. Take each difference, square it, and average.
- **memorize one small batch**: a test. A correct model can learn a few examples by heart. If it cannot, there is a bug.
- **model**: a calculation with many adjustable numbers. Training finds good values for them.
- **momentum**: use an average of the last gradients instead of only the newest one. The steps become calmer.
- **multilayer perceptron (MLP)**: the simplest neural network: a few layers with an activation function between them.
- **Muon**: an optimizer that makes all directions of a step equally strong. It is used for the matrices inside a network.
- **neural network**: a model made of layers.
- **optimizer**: the rule that uses the gradients to change the model.
- **parameter**: one adjustable number inside a model. Also called a weight.
- **profiling**: measure how much time each part of a program takes.
- **Representation Alignment (REPA)**: a well-known form of feature alignment for diffusion transformers.
- **residual connection**: a layer adds its result to its input instead of replacing it. So the input can always pass through.
- **seed**: a starting number for random results. The same seed gives the same "random" numbers again.
- **sine and cosine waves**: extra inputs that help a small model to see small differences.
- **skip connection**: a shortcut that carries fine details from an early layer straight to a late one.
- **softmax**: turns any numbers into shares that add up to 1. Large numbers get large shares.
- **tensor**: a grid of numbers with any number of dimensions.
- **training step**: look at a batch, measure the loss, and change the model a little.
- **U-Net**: a network shaped like the letter U. It makes a picture smaller, then larger again, with skip connections between both sides.
- **weight averaging**: keep a second copy of the model that follows the trained one slowly, and use the copy to make examples.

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
- **prompt dropping**: replace some prompts with empty ones in training, so that guidance works. Its usual name is condition dropout.
- **sampling**: making something new: start from noise and follow the model's directions.
- **uniform**: a way to pick random numbers. All values are equally likely.
- **velocity**: the direction and speed of a moving point. The model predicts it.
- **velocity field**: an arrow at every place, for every flow time.

## Transformers

- **adaLN-Zero**: adaptive layer norm in which all gates start at 0. So a new block does nothing.
- **adaptive layer norm (adaLN)**: the flow time and the label set the scale, the shift, and the gate of each block.
- **attention**: each token compares its question with all others, and takes an average of what the fitting ones have to say.
- **cross-attention**: attention in which the video asks, and another list, such as the words of a prompt, answers.
- **diffusion transformer (DiT)**: a transformer that predicts noise or velocity.
- **full attention**: every token of a video looks at every other token, in all frames.
- **head**: one of several attentions that work side by side, each with its own questions.
- **latent**: the few numbers that an encoder makes from an example. It means hidden.
- **latent cache**: saved latents, so that the encoder runs only once for each clip.
- **patch**: a small square piece of a picture.
- **position**: tells the model where a token belongs. Attention alone does not know the order of the tokens.
- **prompt**: a sentence that tells the model what to show.
- **query, key, and value**: the three lists that each token makes for attention: what I look for, what I have, and what I say.
- **rotary position embedding (RoPE)**: turn queries and keys by an angle that depends on their position. Then their fit depends only on the distance.
- **space-time patch**: a small piece of a clip. In this course it covers one frame. Large models often join several frames.
- **split attention**: each token looks first at its own frame, and then at its own place in all frames. This is much cheaper than full attention.
- **starting picture**: a given first frame that the model continues. Its flow time is already 1.
- **text reader**: a network that turns a prompt into lists of numbers. Its usual name is text encoder.
- **time compression**: joining several frames into one latent frame.
- **token**: a list of numbers that stands for one piece of the input.
- **tokenizer**: cuts a text into words or pieces of words, and gives each piece a number.
- **transformer**: a network made of blocks. In each block the tokens ask each other, and then each one thinks alone.
- **variational autoencoder (VAE)**: an autoencoder that also learns how much noise each of its numbers can bear.
- **video time**: the number of a frame in a clip. It has nothing to do with flow time.
- **word table**: the list that gives each word a number. Its usual name is vocabulary.

## World models

- **action**: a button that a player presses, such as "up". It changes the next frame.
- **causal mask**: a table that says who may look at whom. No frame may look at a later one.
- **critic**: a model that learns, all the time, what a student makes at the moment. It shows where the student already has too many results.
- **diffusion forcing**: a way to train in which each frame of a clip has its own flow time. The model learns to use a past that is not perfect.
- **distillation**: passing the skill of a slow model on to a fast one, which is called the student.
- **distribution matching distillation (DMD)**: a teacher and a critic both guess the clean version of a noisy result. The difference of their guesses moves the student.
- **drift**: the slow loss of quality in a long video, because small mistakes add up.
- **early moments**: the flow times close to pure noise. There, the model decides where things go.
- **key frames**: a few old frames that stay in the notes, while the ones between them are thrown away.
- **key-value cache**: the saved keys and values of finished frames. So the model never reads a frame twice. Many people call it Key-Value (KV) cache.
- **rollout**: a video that the model makes frame by frame, each one after its own earlier frames.
- **response delay**: the time from a key press to the first picture that knows about it.
- **self forcing**: training a fast student on its own free videos. No real video fits them, so a teacher judges each frame.
- **self-rollout**: training on a past that the model made itself, so that it learns to repair its mistakes.
- **shortcut model**: a model that also knows how far it will jump. It learns that one large jump equals two half jumps, so it needs no teacher.
- **teacher forcing**: training each frame with the true frames before it.
- **window**: how many frames back a frame may look.
- **world model**: a model that continues a world step by step, and can react to actions.

## Sound

- **codec**: two programs or networks that belong together. One makes sound or video small, and the other one turns it back.
- **Descript Audio Codec (DAC)**: an open sound codec with trained weights, made for all kinds of sound.
- **link**: cross-attention between two models. The tokens of one model ask those of the other one.
- **one stream**: a design with one model for picture and sound. Both kinds of tokens go through the same blocks.
- **pitch**: how high or low a tone sounds. It is the number of vibrations per second.
- **sample rate**: how many numbers describe one second of sound. This course uses 16,000.
- **shared clock**: positions in seconds for picture and sound, so that equal moments have equal positions.
- **snake**: an activation function that contains a wave. It helps a network to make sounds that repeat.
- **sound of the step**: the sound between the frame before and this frame. In a playable world, each frame gets this sound, because the button for it is known.
- **spectrogram**: a picture of a sound. It shows how strong each pitch is at each moment.
- **timing error**: how far an impact in the picture and its sound lie apart, in milliseconds.
- **two streams**: a design with two models side by side, one for the picture and one for the sound. Links connect them.
- **waveform**: a sound as a long row of numbers. Each one says where the membrane of a speaker is at this moment.

## Data

- **bucket**: an allowed shape of clips. Each batch takes clips from one bucket only.
- **caption**: a text that says what a clip shows.
- **cut**: a sudden jump from one camera or scene to the next.
- **data card**: a page with facts about a dataset: source, version, license, how it was made, and limits.
- **decoder (video file)**: the program that turns a video file back into frames.
- **fingerprint**: a short description that lets us compare. The one of a clip stays nearly the same in copies, so it finds them. The one of a file changes with every byte, so it shows if the file is still the same.
- **frame rate**: the number of frames per second.
- **license**: the text that says what you may do with a work of somebody else.

## Measuring

- **blind comparison**: a person picks the better of two clips without knowing which model made which.
- **efficiency ledger**: our table of techniques, with their effect on speed, memory, and quality on one device.
- **feature distance**: compares two groups of clips by the averages and spreads of their features. Smaller means more alike.
- **features**: a short list of numbers with which a trained network describes a clip.
- **Fréchet Video Distance (FVD)**: a well-known feature distance for videos, with features from a large network.
- **known-answer score**: a score that is possible because we know the rules of the world, such as "a ball bounces evenly".
- **range over seeds**: the lowest and the highest result of several runs that differ only in their seed.
- **report card**: one page about a finished world, with its scores, speed, training time, memory, cost, and computer.
- **spread**: how far numbers usually lie from their average. Its usual name is standard deviation.
- **variety**: how different the results of a model are when only the noise changes. A model can lose it while each single result still looks good.

## Large runs and finished models

- **balancing**: a small extra loss, so that every expert gets a fair share of the tokens.
- **compute budget**: how many calculations you can pay for. Hours on a graphics card are one way to say it.
- **data parallel**: several graphics cards hold the same model. Each one looks at other examples, and they average their gradients.
- **Direct Preference Optimization (DPO)**: tuning with preference pairs. The model gets better at the winner of a pair, and worse at the loser, compared with a frozen copy.
- **expert**: one of several networks that share the work. Only one or a few of them work at a time.
- **fine-tuning**: training a finished model a little more, for a new task or a new subject.
- **fooling the judge**: a model finds a way to please the judge that we did not want. Its usual name is reward hacking.
- **Fully Sharded Data Parallel (FSDP)**: PyTorch's way to split a model. Each graphics card keeps a slice of every table of weights, and borrows the other slices when it needs them.
- **Low-Rank Adaptation (LoRA)**: fine-tuning that leaves the model as it is, and trains only two small tables next to each large one.
- **Mixture-of-Experts (MoE)**: a layer with several experts. A router sends each token to the best one.
- **preference pair**: two results for the same prompt, and the choice of a judge between them.
- **quantization**: storing the numbers of a finished model with fewer bits, for example 8 instead of 32.
- **reference model**: a frozen copy from before the tuning. It shows how far the new model has moved away.
- **router**: a small layer that decides which expert a token goes to.
- **scaling efficiency**: how much faster several graphics cards are, compared with perfect sharing. 100% means that two cards need half the time.
- **scaling law**: a regular way in which the error falls when the training, the data, or the model grows.
- **splitting a model**: each graphics card holds only a part of the weights. We need it when the model is too large for one card.
- **step cache**: reuse the result of an earlier drawing step when the next one would be nearly the same.
- **streaming**: showing the first frames while the model still makes the next ones.
- **time to first frame**: how long a viewer waits for the first picture.
- **worker**: one of several copies of a program that work together. Usually, there is one for each graphics card.

## Working method

- **checkpoint**: a saved model.
- **Practice World**: the small world of moving shapes used in most chapters. We made it, so we always know the right answer.
- **reference laptop**: the computer on which we measured the laptop results, an Apple M4 Pro with 24 GB of memory.
- **settings file**: a small text file with all choices for a run, such as the learning rate.
- **smoke run**: a very short run that only shows that everything works.
- **stage**: one part of a long piece of work. It reads files, does one job, and writes new files for the next stage.
