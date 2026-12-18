"""COMMON WORDS, MANY TIMES (2026-12-14).  evalout/probe_spell.py: spelling follows exposure ('say X' right 4/24 never practised, 7/24 at 1-2 times, 17/24 at 50+), and almost all
of the 29,000 words in the practice were seen once or twice - many of them programming words.  Here about a thousand everyday words are each practised 16 times.
The held-out test words (build_und.NEW_WORDS, the far words) and the words of the user's own tests (triangular, rectangular, prism) stay out.
python build_vocab.py [processes] [--count]  ->  data_vocab.pt (practice), data_vocab_test.pt ('say X' of 160 of the words, new renderings)"""
import random, sys
import build_und as u
import build_und2 as u2

WORDS = """
dog cat horse cow pig sheep goat chicken duck goose turkey rabbit mouse rat hamster squirrel fox wolf bear deer moose lion tiger leopard monkey ape gorilla elephant giraffe zebra
camel donkey mule pony kitten puppy calf lamb piglet chick frog toad turtle tortoise snake lizard crocodile alligator fish shark whale dolphin seal otter beaver badger raccoon
skunk hedgehog bat owl eagle hawk falcon crow raven pigeon dove parrot swan penguin ostrich peacock robin sparrow seagull flamingo pelican bee wasp ant fly moth butterfly beetle
spider worm snail slug crab lobster shrimp octopus squid jellyfish starfish clam oyster panda koala kangaroo cheetah jaguar buffalo bison reindeer walrus salmon trout tuna cod
apple banana orange lemon lime grape peach pear plum cherry berry strawberry melon mango pineapple coconut avocado tomato potato onion garlic pepper lettuce cabbage celery
cucumber pumpkin squash corn bean pea rice wheat oat barley bread toast bagel muffin biscuit cookie cake pie donut pancake waffle cereal porridge soup stew salad sandwich
burger pizza pasta noodle sauce gravy cheese butter milk cream yogurt egg bacon sausage ham beef pork steak meat salt sugar honey jam jelly syrup candy chocolate vanilla
cinnamon ginger mustard ketchup vinegar oil flour dough juice water coffee tea soda lemonade wine beer snack meal breakfast lunch dinner supper dessert feast picnic
head face hair forehead eyebrow eyelash eye nose mouth lip tooth teeth tongue chin cheek jaw ear neck throat shoulder arm elbow wrist hand finger thumb nail chest stomach belly
back hip leg knee ankle foot feet toe heel skin bone blood heart lung brain muscle nerve liver kidney
house home room kitchen bathroom bedroom office hall attic cellar basement garage porch balcony roof ceiling floor wall stairs step fence gate yard chimney fireplace cupboard
closet shelf drawer cabinet counter sink tap bathtub shower toilet mirror table desk stool bench sofa couch cushion curtain carpet rug mattress sheet quilt towel soap sponge
brush comb broom mop bucket bin basket crate barrel jar bottle can lid cork plate bowl dish saucer mug glass pitcher kettle teapot pot pan oven stove fridge freezer toaster
blender spoon fork knife chopsticks napkin tray apron oven clock watch radio television phone camera computer keyboard screen printer battery cable plug socket switch bulb
lantern torch match lighter fan heater vacuum iron scissors needle thread yarn wool cloth fabric ribbon string rope cord chain wire hook nail screw bolt nut washer hinge
latch lock handle knob spring wheel axle gear lever pulley ramp wedge tool saw drill hammer wrench pliers chisel file ruler tape glue paint crayon marker chalk eraser
paper card envelope stamp letter parcel package notebook journal diary calendar map globe poster sign label ticket receipt coin money wallet purse
shirt blouse sweater jumper coat vest suit dress skirt pants jeans shorts belt tie scarf glove mitten sock boot sandal slipper sneaker helmet hood cap crown necklace bracelet
ring earring glasses goggles umbrella backpack suitcase pocket button zipper collar sleeve
tree bush shrub grass weed flower rose tulip daisy lily sunflower dandelion leaf branch trunk root bark seed fruit nut acorn pine oak maple willow palm cactus moss fern vine
forest jungle wood meadow field farm barn stable orchard vineyard desert island beach shore coast cliff cave mountain hill valley canyon river stream creek lake pond sea ocean
wave tide bay harbor dock pier bridge road street lane path trail track tunnel highway sidewalk corner crossroad village town city country world earth planet moon sun star
sky cloud rain snow hail sleet storm thunder lightning wind breeze fog mist frost ice dew rainbow flood drought fire flame smoke ash coal stone rock pebble boulder sand mud
clay soil dust dirt metal gold silver copper brass steel tin lead diamond ruby pearl crystal marble granite brick cement timber plastic rubber leather cotton silk linen
car truck bus van taxi train tram subway bicycle bike scooter motorcycle boat ship canoe kayak raft yacht ferry submarine plane jet helicopter glider balloon sled sleigh cart
tractor trailer engine motor brake tire pedal saddle anchor sail oar paddle mast deck cabin cockpit wing propeller
school class lesson teacher student pupil library museum church temple castle palace tower cottage hut tent shed mill factory shop store market bank hotel cafe bakery
hospital clinic station airport park zoo circus theater cinema stadium court prison fort lighthouse windmill fountain statue
mother father mom dad parent child children baby boy girl man woman person people friend neighbor family brother sister son daughter uncle aunt cousin nephew niece grandma
grandpa husband wife bride groom king queen prince princess knight soldier sailor pilot driver farmer baker butcher cook chef waiter nurse doctor dentist lawyer judge police
fireman painter singer dancer actor writer poet artist builder carpenter plumber tailor barber clerk banker grocer miner hunter fisher shepherd merchant captain mayor
toy doll puppet block puzzle game dice chess checkers ball bat racket net goal swing slide seesaw sandbox marble whistle flute violin guitar piano trumpet horn banjo harp
organ bell song music dance story poem joke riddle picture drawing painting
circle square triangle oval cube sphere cone cylinder line dot point edge side angle shape size length width height depth weight
big small little large huge tiny tall short long wide narrow thick thin heavy light fast slow hot cold warm cool wet dry hard soft rough smooth sharp dull clean dirty new old
young fresh stale sweet sour bitter salty spicy loud quiet bright dark deep shallow high low near far full empty open closed rich poor strong weak happy sad angry scared
brave shy proud calm tired sleepy hungry thirsty sick healthy kind mean nice rude funny serious clever silly smart busy lazy early late quick easy difficult simple pretty ugly
round flat curved straight crooked sticky slippery fluffy shiny rusty dusty muddy sandy rocky windy rainy sunny cloudy snowy foggy frozen broken whole loose tight
walk run jump hop skip climb crawl swim dive fly fall stand sit lie sleep wake eat drink bite chew swallow cook bake boil fry wash rinse wipe sweep dust fold pack carry lift
drop throw catch kick hit push pull drag roll spin turn twist bend stretch reach touch hold grab squeeze pinch scratch rub pat wave point clap snap knock ring sing hum
whistle shout yell whisper talk speak tell ask answer call read write draw paint count add learn teach think know remember forget guess wonder dream hope wish want need love
like hate enjoy laugh smile cry frown sigh yawn sneeze cough breathe blink stare look see watch hear listen smell taste feel find lose search hide seek show give take bring
send buy sell pay spend save borrow lend share trade build make break fix mend cut tear sew knit tie untie open shut lock start stop begin finish wait stay leave come
arrive enter exit follow lead chase race win play work rest help try use move shake pour fill spill mix stir chop slice peel grate plant grow water dig rake mow harvest
feed milk ride drive steer park sail row fish hunt camp hike visit travel explore
morning noon afternoon evening night midnight today tomorrow yesterday week month year spring summer autumn winter monday tuesday wednesday thursday friday saturday sunday
january february march april june july august september october november december minute hour second moment
north south east west left right above below under over inside outside before behind beside between around through across along toward
idea plan reason answer question problem number word name sound voice noise silence light shadow color smell taste touch dream memory secret promise surprise gift prize party
holiday birthday wedding vacation journey trip adventure danger safety help trouble mistake lesson rule law peace war fear joy anger pride luck magic truth news
"""


def vocabulary():
    practice, far = u2.vocab()
    _, out_words, new_words = u.say_words()
    banned = set(far) | set(out_words) | set(new_words) | set(u.NEW_WORDS) | {"triangular", "rectangular", "prism"}
    words = sorted({w for w in WORDS.split() if w.isalpha() and w not in banned})
    return words, banned


def sentences(per_word=16):
    words, banned = vocabulary(); g = random.Random(20261214); train = []
    for w in words:
        for i in range(per_word):
            c = g.choice(u.COLORS)
            if i < per_word // 2: train.append((f"say {w}.", w))
            elif i % 4 == 3: train.append((f"my {w} is {c}. what color is my {w}?", f"your {w} is {c}"))
            else: train.append((f"the {w} is {c}. what color is the {w}?", f"the {w} is {c}"))
    g.shuffle(train)
    test = [(f"say {w}.", w) for w in random.Random(3).sample(words, 160)]
    return train, test, words


if __name__ == "__main__":
    train, test, words = sentences()
    print(f"{len(words)} words | {len(train)} practice sentences | {len(test)} test", flush=True)
    for q, a in random.Random(2).sample(train, 4): print("   ", q, "->", a)
    if "--count" not in sys.argv:
        import torch
        st = torch.load("data_p17r.pt")["stats"]; n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
        u.render(test, "vocab_test", n, st); u.render(train, "vocab", n, st)
