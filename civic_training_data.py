"""Curated civic grievance training dataset for the TF-IDF + Logistic Regression classifier.

Contains clearly synthetic training examples across all 7 civic categories
in English as well as Hindi/Hinglish terms commonly used in Indian civic reporting.
Used strictly for training the transparent baseline ML classifier; never presented
as real citizen complaints.
"""

CATEGORIES = [
    "Potholes & Damaged Roads",
    "Garbage Accumulation",
    "Water Leakage",
    "Broken Streetlights",
    "Drainage & Sewage",
    "Water Supply Issues",
    "Public Sanitation",
]

CATEGORY_TO_DEPARTMENT = {
    "Potholes & Damaged Roads": ("ROADS", "Public Works & Roads Department"),
    "Garbage Accumulation": ("SWM", "Solid Waste Management"),
    "Water Leakage": ("WATER", "Water Supply & Pipeline Maintenance"),
    "Broken Streetlights": ("ELEC", "Street Lighting & Electrical Cell"),
    "Drainage & Sewage": ("DRAIN", "Stormwater Drainage & Sewerage"),
    "Water Supply Issues": ("WATER", "Water Supply & Pipeline Maintenance"),
    "Public Sanitation": ("SANIT", "Public Health & Sanitation"),
}

# List of (text, category) pairs for supervised classification training.
TRAINING_SAMPLES = [
    # 1. Potholes & Damaged Roads
    ("Deep pothole in the middle of the road near the school gate causing accidents", "Potholes & Damaged Roads"),
    ("Asphalt road is completely broken and uneven after rain near main chowk", "Potholes & Damaged Roads"),
    ("Multiple potholes on MG Road making two wheeler riding very dangerous", "Potholes & Damaged Roads"),
    ("Road surface has caved in near bus stop causing traffic jam", "Potholes & Damaged Roads"),
    ("Damaged speed breaker and cracked tarmac outside hospital entrance", "Potholes & Damaged Roads"),
    ("Large crater on link road needs urgent patchwork and tar repair", "Potholes & Damaged Roads"),
    ("Sadak par bada gaddha hai school ke pass bike gir rahi hai", "Potholes & Damaged Roads"),
    ("Road tooti hui hai aur mitti gaddhe mein bhar gayi hai", "Potholes & Damaged Roads"),
    ("Footpath tiles broken and road edges damaged near railway crossing", "Potholes & Damaged Roads"),
    ("Heavy vehicle damage caused deep ruts and potholes on highway service lane", "Potholes & Damaged Roads"),
    ("सड़क पर बड़ा गड्ढा है स्कूल के पास दुर्घटना हो रही है", "Potholes & Damaged Roads"),
    ("मुख्य सड़क पूरी तरह टूटी हुई है और गड्ढों में पानी भरा है", "Potholes & Damaged Roads"),

    # 2. Garbage Accumulation
    ("Garbage pile overflowing from community dustbin for four days", "Garbage Accumulation"),
    ("Uncollected household trash and plastic waste dumped on street corner", "Garbage Accumulation"),
    ("Municipal waste collection van has not visited Sector 4 this week", "Garbage Accumulation"),
    ("Rotting organic garbage attracting stray animals and bad smell near market", "Garbage Accumulation"),
    ("Open dumping of construction debris and solid waste beside park wall", "Garbage Accumulation"),
    ("Overflowing garbage bin near vegetable mandi needs immediate lifting", "Garbage Accumulation"),
    ("Kachra gaadi nahi aayi aur gali mein kachre ka dher laga hai", "Garbage Accumulation"),
    ("Dustbin bhar gaya hai aur road par kooda fail raha hai", "Garbage Accumulation"),
    ("Dry and wet waste piled up behind residential apartments", "Garbage Accumulation"),
    ("Street sweepers have not cleaned accumulated litter on market lane", "Garbage Accumulation"),
    ("गली में कचरे का ढेर लगा है और बदबू आ रही है", "Garbage Accumulation"),
    ("कूड़ादान भर गया है और कचरा सड़क पर फैल रहा है", "Garbage Accumulation"),

    # 3. Water Leakage
    ("Main drinking water pipeline burst near junction wasting clean water", "Water Leakage"),
    ("Continuous water leakage from underground municipal pipe flooding lane", "Water Leakage"),
    ("Broken valve on overhead tank supply line leaking gallons of water", "Water Leakage"),
    ("Pipe joint leaking steadily near metro pillar creating mud and puddle", "Water Leakage"),
    ("Fresh water gushing out from damaged roadside pipe since morning", "Water Leakage"),
    ("Water main crack near temple square causing low pressure and wastage", "Water Leakage"),
    ("Paani ki pipeline toot gayi hai aur road par paani beh raha hai", "Water Leakage"),
    ("Nagar nigam ki pipe line se lagatar paani leak ho raha hai", "Water Leakage"),
    ("Leaking municipal water meter box outside colony gate", "Water Leakage"),
    ("Burst supply pipe spraying water on electric pole and pavement", "Water Leakage"),
    ("पानी की पाइपलाइन फूट गई है और सड़क पर पानी बह रहा है", "Water Leakage"),
    ("भूमिगत पाइप से लगातार पानी का रिसाव हो रहा है", "Water Leakage"),

    # 4. Broken Streetlights
    ("Five consecutive streetlights are not working making the stretch pitch dark", "Broken Streetlights"),
    ("Broken LED streetlight pole flickering and turned off near women hostel", "Broken Streetlights"),
    ("Street lamp fused for two weeks on residential colony main road", "Broken Streetlights"),
    ("Dark alley with non functional street lights creating safety risk at night", "Broken Streetlights"),
    ("Loose hanging wires and dead streetlight near park entrance", "Broken Streetlights"),
    ("Timer fault keeps streetlights off all night on bypass service road", "Broken Streetlights"),
    ("Street light kharab hai aur raat mein poora andhera rehta hai", "Broken Streetlights"),
    ("Bijli ka khambha aur street lamp band pada hai hafte bhar se", "Broken Streetlights"),
    ("Night visibility is zero because street lamps are out near railway station", "Broken Streetlights"),
    ("Damaged streetlight bracket and blown bulb on school lane", "Broken Streetlights"),
    ("स्ट्रीट लाइट खराब है और रात में पूरा अंधेरा रहता है", "Broken Streetlights"),
    ("सड़क की बत्ती कई दिनों से बंद पड़ी है", "Broken Streetlights"),

    # 5. Drainage & Sewage
    ("Blocked stormwater drain overflowing dirty sewage onto residential road", "Drainage & Sewage"),
    ("Open manhole without cover near market road posing grave danger", "Drainage & Sewage"),
    ("Clogged sewer line backing up foul black water into street", "Drainage & Sewage"),
    ("Nali choked with silt and plastic causing waterlogging after light rain", "Drainage & Sewage"),
    ("Broken drainage slab and overflowing gutter outside clinic", "Drainage & Sewage"),
    ("Sewage chamber overflowing near apartment basement entrance", "Drainage & Sewage"),
    ("Nali jaam hai aur ganda naala ka paani road par beh raha hai", "Drainage & Sewage"),
    ("Sewer line block ho gayi hai aur gutter overflow ho raha hai", "Drainage & Sewage"),
    ("Storm drain blocked at T-junction flooding pedestrians", "Drainage & Sewage"),
    ("Foul smelling sewage water stagnant outside primary school", "Drainage & Sewage"),
    ("नाली जाम है और गंदा सीवर का पानी सड़क पर बह रहा है", "Drainage & Sewage"),
    ("मैनहोल का ढक्कन टूटा है और गटर ओवरफ्लो हो रहा है", "Drainage & Sewage"),

    # 6. Water Supply Issues
    ("No municipal tap water supply in our ward for the past three days", "Water Supply Issues"),
    ("Very low water pressure in residential taps during morning supply hours", "Water Supply Issues"),
    ("Contaminated muddy yellow water coming from drinking water tap", "Water Supply Issues"),
    ("Irregular drinking water supply schedule leaving families without water", "Water Supply Issues"),
    ("Tap water has foul odor and sediments in Block C apartments", "Water Supply Issues"),
    ("Water tanker not arriving despite acute drinking water shortage", "Water Supply Issues"),
    ("Nagar nigam ka paani teen din se nahi aa raha hai", "Water Supply Issues"),
    ("Nal mein ganda aur peela paani aa raha hai peene layak nahi", "Water Supply Issues"),
    ("Morning water supply pressure too weak to reach ground floor tanks", "Water Supply Issues"),
    ("Drinking water supply cut off without prior notice in colony", "Water Supply Issues"),
    ("तीन दिन से नल में पानी की सप्लाई बंद है", "Water Supply Issues"),
    ("पीने के पानी में गंदा और बदबूदार पानी आ रहा है", "Water Supply Issues"),

    # 7. Public Sanitation
    ("Public toilet near bus stand is filthy with broken taps and no water", "Public Sanitation"),
    ("Mosquito breeding in stagnant dirty water near community park", "Public Sanitation"),
    ("Dead animal carcass lying unattended near highway bridge causing stench", "Public Sanitation"),
    ("Public urinal overflowing and uncleaned for days near railway gate", "Public Sanitation"),
    ("Lack of fogging and sanitization leading to severe mosquito menace", "Public Sanitation"),
    ("Unhygienic public toilet facility without lighting or caretaker", "Public Sanitation"),
    ("Public shauchalaya bahut ganda hai aur safai nahi hoti", "Public Sanitation"),
    ("Machhar bahut badh gaye hain fogging aur safai ki zarurat hai", "Public Sanitation"),
    ("Open defecation and poor sanitation near vacant municipal plot", "Public Sanitation"),
    ("Foul hygiene and clogged washroom drains at public market complex", "Public Sanitation"),
    ("सार्वजनिक शौचालय बहुत गंदा है और सफाई नहीं हो रही है", "Public Sanitation"),
    ("गंदगी के कारण मच्छर फैल रहे हैं और बीमारी का खतरा है", "Public Sanitation"),
]
