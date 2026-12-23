# Title-assisted sentence evidence audit

## Result

The audit covered **150 MuSiQue-Ans calibration questions and 450 hops**. With paragraph titles available, **52 of 150 questions (34.7%)** have verified sentence evidence for every decomposed hop. We found **no additional label that met the verification rule** beyond the title-dependent labels already recorded in v3. The closest remaining cases often contain the expected answer but leave a relationship, date, or referent uncertain.

| Evidence status | Hops | Share of 450 |
| --- | ---: | ---: |
| Sentence text is sufficient | 291 | 64.7% |
| Sentence text and its title are sufficient | 26 | 5.8% |
| Unresolved with titles available | 133 | 29.6% |
| **Verified with titles available** | **317** | **70.4%** |

## How many hops were verified per question?

Each cell counts questions with **exactly** that many verified hops. Bold numbers in the question-type rows show questions with every hop verified. A dash means the count is impossible for that question type.

### Sentence text and paragraph titles

| Question type | 0 verified | 1 verified | 2 verified | 3 verified | 4 verified | Total questions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2-hop | 2 | 20 | **28** | — | — | 50 |
| 3-hop | 1 | 9 | 26 | **14** | — | 50 |
| 4-hop | 0 | 4 | 14 | 22 | **10** | 50 |
| **Total** | **3** | **33** | **68** | **36** | **10** | **150** |

Of the 50 four-hop questions, 22 have exactly 3 verified hops and 10 have all 4. Across all question types, **52 of 150** have every hop verified. Of the remaining 98 questions, **68** are missing one verified hop, **25** are missing two, and **5** are missing three.

### Sentence text alone

| Question type | 0 verified | 1 verified | 2 verified | 3 verified | 4 verified | Total questions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2-hop | 2 | 24 | **24** | — | — | 50 |
| 3-hop | 2 | 13 | 26 | **9** | — | 50 |
| 4-hop | 0 | 7 | 18 | 16 | **9** | 50 |
| **Total** | **4** | **44** | **68** | **25** | **9** | **150** |

Sentence text alone verified every hop for **42 of 150** questions. Allowing titles brought that to **52**, completing 4 more two-hop questions, 5 more three-hop questions, and 1 more four-hop question.

## What counted as evidence

- A title can identify the subject of a pronoun or cast list, name the film containing a scene, or specify the scope of a table. It applies to the sentences from its own paragraph.
- Evidence may span sentences and paragraphs in the same question. Each link must be supported by the available text and titles. A matching name alone does not establish a family tie, a country, a boundary, or an event date.
- The audit uses MuSiQue's original decomposed question and gold answer. A different answer supported by the passage is recorded as a conflict, with the existing label left unresolved.
- If a sub-question refers to an earlier hop with a placeholder such as `#1`, the reviewer fills it in with that hop's gold answer. The earlier hop gets its own evidence label. These gold answers and labels are only used for offline scoring.
- The audit checks the decomposed hops. The separate reader subset also requires evidence that answers the original composed question.

I reconciled the sentence IDs, exact text, character offsets, and required titles against the archived calibration catalogue for all 150 questions. I reread the 26 title-dependent labels, prioritized the 68 single-gap questions, and screened the other candidate passages for all 133 unresolved hop instances by title, entity names, and answer wording. I read the relevant passages in context before deciding whether a candidate supported the missing link. The results describe the evidence available in these original calibration passages and their titles.

## The 24 two-hop questions with one body-verified hop

Four already have a verified second hop when the relevant title is present. The other 20 still have one unresolved hop and are listed first in the case table below.

| Question ID | Title and sentence IDs | What the title supplies |
| --- | --- | --- |
| `2hop__483813_20122` | *Queen (band)* with `p14_s3`, `p14_s4` | Identifies the band Peter Grant tried to sign. |
| `2hop__360151_71652` | *2018 Malaysian general election* with `p3_s0`, `p3_s1` | Identifies the specific election in which the alliance won enough seats to govern. |
| `2hop__452247_135703` | *Nigeria* with `p0_s0` | Supplies the country name omitted from the sentence linking it to the Niger River. |
| `2hop__370935_47314` | *Country Strong* with `p16_s0` | Identifies the film for the cast entry that pairs Tim McGraw with James Canter. |

### Cases where the distinction mattered

- **A title can expose a wrong referent.** *Colin Bateman (footballer)* and `p15_s0` establish a birthplace in Hemel Hempstead for the footballer. The preceding hop names Colin Bateman as the author of the *Eddie & the Gang with No Name* novels. A shared name is insufficient to connect the two people.
- **A title cannot give a number a different meaning.** *Civil rights movement* and `p19_s2` report Mississippi's turnout percentage and its count of elected officials. The question asks for the largest number of Black voters.
- **A plausible geographical answer can still lack a text link.** *Columbia Bar* and `p6_s0` identify the mouth of the Columbia River. None of the reviewed candidate passages established that this river mouth is where it enters the Pacific, so the additional constraint remains unresolved.
- **An alternative passage can reveal a conflicting answer.** In `3hop1__92903_53576_67134`, the supporting paragraph dates the deposition of the western Roman emperor to 476. Other candidate passages explicitly date the East–West Schism to 1054. The existing gold answer of 476 stays unresolved under the original wording.

## Using the labels

The 291 text-only hops can be scored individually, including those from questions with incomplete chains. The 26 title-dependent hops apply to an evidence condition that includes their paragraph titles. The 52 complete decompositions count support for decomposed hops. Reader eligibility requires checking the original composed question as well. That extra check is included in the existing 39-question sentence-only reader set. [V3 sentence labels](../data/benchmark/calibration/sentence_labels_v3.jsonl) · [Sentence-only reader inputs](https://github.com/DrHieuALaska/Reproducing-and-Enhancing-IterCOMP/blob/76c1316d9ad9c01a5c6eb78b2d347fc441026849/data/benchmark/calibration/sentence_oracle_inputs_v3.jsonl)

The [paired calibration experiment](../output/stop_with_titles_baseline_analysis.md) compared sentence-level `stop` with and without paragraph titles on the same 150 questions. With titles enabled, BGE-M3 scores the title and sentence together, and the controller and reader see the title beside each retained sentence. Gold labels are used after inference.

## Baseline selection

The title-enabled answer-only control is [IterCOMP + stop with paragraph titles](../configs/itercomp_stall_stop_with_titles.yaml). It was selected using `calibration_stop_titles_fa92b351784c.zip`. Both runs used the same calibration inputs, checkpoints, prompts, sentence segmentation, P90 cutoff, and stall rule.

| Measure | `stop_no_titles` | `stop_with_titles` |
| --- | ---: | ---: |
| Answer EM | 10.00% | **14.00%** |
| Answer F1 | 13.96% | **18.96%** |
| Answer EM, blank answers receive zero credit | 9.33% (14/150) | **14.00% (21/150)** |
| Answer F1, blank answers receive zero credit | 13.30% | **18.96%** |
| Body-verified hops kept | 199/291 | **206/291** |
| Title-dependent hops with complete evidence | 0/26 | **18/26** |
| All verified hops with complete evidence | 199/317 | **224/317** |
| Fully labeled questions with complete evidence | 13/52 | **21/52** |
| Mean reader context tokens | 439.5 | 508.1 |
| Mean total LLM tokens per question | 2,420.4 | 2,411.1 |
| Mean controller calls per question | 2.62 | 2.26 |

When blank answers receive zero credit, nine questions became correct and two became incorrect. Exact matches rose from 9 to 11 for two-hop questions, 4 to 6 for three-hop questions, and 1 to 4 for four-hop questions. Each group has 50 questions. See the [final takeaway](../output/final_takeaway.md) for the held-out evaluation and revised reader comparison.

The [title-enabled bridge replay](https://github.com/DrHieuALaska/Reproducing-and-Enhancing-IterCOMP/blob/76c1316d9ad9c01a5c6eb78b2d347fc441026849/data/benchmark/calibration/bridge_followup_cases_stop_with_titles.json) uses the same run and v3 labels. It contains 38 decisions with complete saved follow-up rankings, including 9 inside the cutoff, 5 near it, 1 in between, and 23 far below. Four cases use title-dependent evidence for the bridge or target hop. The [37 no-title decisions](https://github.com/DrHieuALaska/Reproducing-and-Enhancing-IterCOMP/blob/76c1316d9ad9c01a5c6eb78b2d347fc441026849/data/benchmark/calibration/bridge_followup_cases_stop_no_titles.json) remain available for historical comparisons.

## Appendix A. Questions with exactly one unresolved hop

Every row in this appendix remains unresolved with titles available. The paragraph index refers to MuSiQue's original supporting paragraph. The reason also reflects nearby passages checked where they supplied a plausible alternative.

### 2-hop questions (20)

| Question ID | Unresolved hop | Annotated title | Why the title and text are insufficient |
| --- | ---: | --- | --- |
| `2hop__147409_430` | 1 | Wacław Berent (`p15`) | The Berent passage places his death and an earlier return in Warsaw. Its title establishes his identity, while the Warsaw and Chopin passages leave his residence at death unverified. |
| `2hop__158366_370960` | 1 | Civil rights movement (`p19`) | Highest turnout percentage does not establish the largest number of Black voters. |
| `2hop__179924_333904` | 2 | Men of Tomorrow (`p9`) | The film names both Kordas as collaborators. The sibling passage supplies the general concept and supplies no link between these people. |
| `2hop__534137_180414` | 2 | WMRE (`p13`) | The paragraph refers to Jefferson County, West Virginia. The linked hop specifies Jefferson County, Alabama. The sentence describes radio coverage and leaves the county seat unverified. |
| `2hop__141877_472011` | 1 | English Settlement (`p14`) | The source identifies an XTC album. The sub-question calls it a song. |
| `2hop__36651_63835` | 2 | Treaties of the European Union (`p15`) | The sentence identifies two core treaties and their signing histories. It does not establish one signing as the event that created the basis of the EU. |
| `2hop__96945_155490` | 2 | Franklin Institute (`p8`) | The institute passage dates its founding to 1824. The Elliott Cresson passage dates the award, so neither supplies an opening date. |
| `2hop__498856_62302` | 2 | 2016–17 Chelsea F.C. season (`p18`) | The 2016–17 season title supplies the season. The body lists three scorers in a preseason match and leaves first goal order unverified. |
| `2hop__275076_43463` | 1 | Christmas Carol: The Movie (`p0`) | The film title fixes the adaptation. The body credits Dickens with the novella, and the nearby adaptations also leave this film’s screenplay credit unverified. |
| `2hop__95281_568514` | 2 | Trivial (film) (`p4`) | Shows the two people as cast members without establishing a marriage. |
| `2hop__689512_67150` | 1 | Akinoshū Kenji (`p13`) | The passage says the wrestler is from Hiroshima. The separate birth clause supplies a date only. |
| `2hop__87786_72045` | 1 | Will You Still Love Me? (song) (`p6`) | The title identifies Chicago’s Will You Still Love Me? The candidate text supplies no link between that recording and the longer wording in the sub-question. |
| `2hop__858191_26382` | 1 | Raymond O. Faulkner (`p15`) | The title identifies Raymond Faulkner. The nearby University College London passage about Josephine Barnes concerns a different person as well. |
| `2hop__127564_50751` | 1 | LaLa DX (`p12`) | The LaLa DX title and serialization passage establish which publication is meant. The adjectives Japanese and shōjo describe origin or genre without stating the magazine’s language. |
| `2hop__136570_49870` | 2 | San Francisco (`p1`) | The sentence gives the Spanish meaning of San Francisco. The naming history and intended namesake remain unverified. |
| `2hop__118355_825694` | 2 | Con el diablo en el cuerpo (`p13`) | The relation shown is director and cast member, with no evidence of marriage. |
| `2hop__132549_120207` | 2 | Daewoo (`p14`) | The Daewoo title resolves the subject of the bankruptcy sentence. The date is attached to bankruptcy and leaves dissolution unverified. |
| `2hop__228063_49870` | 2 | San Francisco (`p1`) | The sentence gives the Spanish meaning of San Francisco. The naming history and intended namesake remain unverified. |
| `2hop__107338_62309` | 2 | United States in the Korean War (`p6`) | The Battle of Osan is the first battle involving U.S. troops in the passage. The start of U.S. involvement in the war remains unverified. |
| `2hop__33443_24815` | 1 | Flowering plant (`p7`) | The phrase is attributed to Darwin in possessive form, but the source does not establish who coined it. |

### 3-hop questions (26)

| Question ID | Unresolved hop | Annotated title | Why the title and text are insufficient |
| --- | ---: | --- | --- |
| `3hop1__75023_58494_1861` | 2 | The Terminal (`p19`) | New York is where the character gets stranded. His origin is absent from this excerpt. |
| `3hop1__143852_596209_40232` | 2 | Live from Los Angeles (`p2`) | Los Angeles appears in the album title, without a statement about the place of death. |
| `3hop1__72219_35341_79479` | 1 | History of England (`p10`) | Describes England arising historically within Britain, without establishing that Britain was an earlier name for England. |
| `3hop1__822883_65665_490716` | 3 | Redneck Friend (`p8`) | American modifies Jackson Browne. Lindley is mentioned as a guest performer. |
| `3hop2__280480_131592_606586` | 1 | Monett, Missouri (`p4`) | The city is in both counties. A shared boundary remains unverified. |
| `3hop1__61746_67065_54854` | 1 | Finding Dory (`p0`) | Two Finding Dory excerpts identify a remembered home in California and a later rescue at an institute. The latter passage leaves that institute unnamed and does not firmly place the main action in California. |
| `3hop1__256974_652332_69397` | 2 | Horace Parlan (`p5`) | Washington is the site of a collaboration, with no death relation given. |
| `3hop1__231584_498071_60108` | 2 | Grant Lee Buffalo (`p3`) | The band's base and previous membership are stated, with no place of formation. |
| `3hop1__159915_46321_68345` | 3 | Isthmus of Panama (`p10`) | The date is the reported emergence of islands. The plate collision was already ongoing. |
| `3hop2__162189_219366_73761` | 3 | Kurdistan (`p15`) | The text links the territory to Kurdish claims but does not establish the three-country scope of the question. |
| `3hop1__376496_782071_738598` | 3 | Cape plc (`p13`) | The Cape plc and Hackney titles point to a company and a parish. The company’s national description and its Middlesex address do not explicitly locate the county in the United Kingdom. |
| `3hop1__107676_145979_49385` | 2 | Fra Angelico (`p16`) | Rome is where he was summoned to paint, with no location of death given. |
| `3hop2__30654_73799_89329` | 3 | Mother Bethel A.M.E. Church (`p8`) | Bishop Francis Asbury dedicated the church. The source attributes organizing it to African-American members of another congregation. |
| `3hop2__162189_813639_73761` | 3 | Kurdistan (`p7`) | The text links the territory to Kurdish claims but does not establish the three-country scope of the question. |
| `3hop1__5313_777020_31355` | 2 | William R. Snodgrass Tennessee Tower (`p18`) | The tower title and body establish state offices in Nashville. The Tennessee article excerpt discusses law enforcement and leaves the capital relationship unverified. |
| `3hop1__314513_106790_392305` | 2 | The Cardigans (`p17`) | Sweden is the band's formation country. The question's release relation has no matching statement. |
| `3hop1__357424_308690_708662` | 3 | Richard Mayew (`p8`) | Waynflete recruited a president, with no statement that he founded Magdalen College. |
| `3hop2__307357_79453_66325` | 2 | United States Bicentennial coinage (`p14`) | The Bicentennial coinage title establishes the coins. The Washington design is identified in the obverse discussion, while the question asks about the reverse. |
| `3hop1__709831_450925_760519` | 3 | Massachusetts Route 25 (`p16`) | The Route 25 title and route description put the road in both counties but leave the shared boundary unstated. |
| `3hop1__189405_715233_59314` | 3 | Columbia Bar (`p6`) | The Columbia Bar title identifies the river mouth. The Pacific passage concerns Tuvalu and supplies no geographical link to that mouth. |
| `3hop1__618734_840421_158704` | 2 | St. Botolph's Review (`p1`) | England describes the location of the university journal, without a citizenship statement about Ted Hughes. |
| `3hop1__105813_58005_51880` | 1 | Mapado (`p15`) | South Korea is explicitly the filming location, while the question asks for the film's country of origin. |
| `3hop1__62837_482320_707201` | 3 | Richmond Hill, North Carolina (`p6`) | The river runs alongside a community in the county, without an etymological statement. |
| `3hop1__129597_517267_451901` | 3 | Redwood County Poor Farm (`p7`) | The county-run institution is in Redwood Falls, but the county seat is not identified. |
| `3hop1__663442_603923_43805` | 3 | Pacific Ocean (`p10`) | The Caroline Islands are centered within Micronesia, but are presented as an island group rather than a country. |
| `3hop2__107261_411476_62462` | 3 | Muslim conquest of the Levant (`p2`) | The date applies to the invasion of the Levant or Syria. Iraq is not mentioned. |

### 4-hop questions (22)

| Question ID | Unresolved hop | Annotated title | Why the title and text are insufficient |
| --- | ---: | --- | --- |
| `4hop1__677205_9522_41885_126049` | 1 | Ulrich Inderbinen (`p0`) | Zermatt is paired with the birth date. The death entry supplies a date only. |
| `4hop3__21483_551941_473969_24137` | 4 | New Haven, Connecticut (`p7`) | New Haven identifies the city and the body names the weekly student-run Yale Herald. The available Yale University excerpts leave institutional publication unverified. |
| `4hop1__205937_144938_83779_63760` | 3 | Race to Berlin (`p15`) | The Race to Berlin title identifies the event. The body gives the Allies’ decision to leave Berlin to the Red Army and leaves the actual order of arrival unverified. |
| `4hop1__791629_529111_91861_124556` | 3 | Chronology of European exploration of Asia (`p9`) | The exploration chronology gives an all-sea route from Europe to India. The Portuguese discoveries excerpt gives the route around Africa, which does not support the question’s westward Pacific route. |
| `4hop3__778278_796114_130540_242202` | 2 | Joe Gordon (musician) (`p15`) | The gigs in Boston were Joe Gordon's. Charlie Mariano appears as a collaborator. |
| `4hop2__724536_810753_75897_24472` | 1 | Culture of Aruba (`p0`) | South America describes the origin of some indigenous peoples. Aruba itself is identified as a Caribbean island. |
| `4hop1__495205_206801_524406_52808` | 2 | Colin Bateman (footballer) (`p15`) | The title explicitly identifies a footballer born in Hemel Hempstead. The linked novel names an author with the same name, leaving the identity link unsupported. |
| `4hop2__339729_22831_51791_77420` | 3 | Ottoman Tripolitania (`p4`) | Two adjacent sentences establish the Ottoman cession of the provinces that became Libya to Italy. The checked Ottoman titles and passages leave the 1911 condition unverified. |
| `4hop2__724536_810753_75897_28246` | 1 | Culture of Aruba (`p17`) | South America describes the origin of some indigenous peoples. Aruba itself is identified as a Caribbean island. |
| `4hop3__630162_632690_682571_65370` | 2 | Henrico County, Virginia (`p4`) | A county venue near Richmond's city limits does not establish that the county contains the city. |
| `4hop2__53235_90366_57802_311656` | 4 | Naina Yeltsina (`p11`) | The Naina Yeltsina title identifies the wife. The passage places Boris Yeltsin’s funeral in Moscow, while the Russia excerpt covers his political career. |
| `4hop1__12460_31258_43153_32993` | 3 | Appalachian Mountains (`p11`) | The source says the ranges once attained similar elevations before erosion of the Appalachians. Their current relative heights remain unverified. |
| `4hop1__677205_9522_41885_9426` | 1 | Ulrich Inderbinen (`p8`) | Zermatt is paired with the birth date. The death entry supplies a date only. |
| `4hop3__312602_629330_158516_63115` | 2 | Battle of the Tanais River (`p5`) | The battle title and body refer to the Tanais on the Asia–Europe border. The river article separately names the Don and supplies neither the alias nor an unambiguous continent link. |
| `4hop1__40657_35341_71250_135051` | 4 | Trajan (`p15`) | Gens Marcia is a maternal lineage rather than the mother's given name. |
| `4hop2__53235_33840_57802_311656` | 4 | Naina Yeltsina (`p2`) | Moscow is the location of the funeral, without a stated place of death. |
| `4hop1__709382_146811_31223_24603` | 2 | Hank Snow (`p13`) | The excerpt gives a move to Nashville in 1949. Tennessee is a state, and the residence at death remains unverified. |
| `4hop3__73634_75897_26851_19700` | 3 | Strasbourg (`p7`) | The passage names Germans as the threat to the families. It leaves the occurrence of the described transfers unverified. |
| `4hop1__288060_344284_86983_516763` | 4 | Lafayette C. Baker (`p3`) | Lafayette Baker served the Union Army. Andrew Johnson is named as president rather than as a member of the branch. |
| `4hop1__366739_106790_158589_67700` | 2 | The Cardigans (`p1`) | Sweden is the band's formation country. The question's release relation has no matching statement. |
| `4hop1__32903_103178_77757_753032` | 3 | Song dynasty (`p16`) | The Song dynasty title fixes the dynasty. The passage gives its conquest by Kublai Khan’s armies, and the Kublai Khan excerpt gives his later reign. Neither describes defeating the last emperor personally. |
| `4hop2__724536_444580_75897_19629` | 1 | Culture of Aruba (`p4`) | South America describes the origin of some indigenous peoples. Aruba itself is identified as a Caribbean island. |

## Appendix B. Questions with multiple unresolved hops

These 30 questions have 65 unresolved hop instances. The notes record the missing relation or conflicting detail for each remaining hop.

| Question ID | Unresolved hops | Reasons |
| --- | ---: | --- |
| `2hop__74152_15928` | 2 | 1. The span attributes the words to Jesus as speaker, without identifying him as the writer.<br>2. The position attributed to Arians concerns the Son and the Father being of distinct substances. The passage treats sonship as a premise and leaves the question’s narrower attribution ambiguous. |
| `2hop__512017_159115` | 2 | 1. Nationality and the country represented are supplied, but birthplace is absent.<br>2. The passage records a historical currency change after 1898. The text leaves the current official currency unverified. |
| `3hop2__35882_18393_54090` | 2 | 2. The ROK army followed North Korean forces. The UN authorization in the later span applies to UN Command troops following the ROK army.<br>3. 53 counts countries in the Asia-Pacific group, while the question asks for the number of regions. |
| `3hop1__157791_1887_50817` | 2 | 2. The museum and national monument are described together as spanning two states. The body does not give the boundaries of Ellis Island itself.<br>3. The sentences date the announcement and premiere of season eight. The claim that it was the latest season remains unverified. |
| `3hop1__144079_84467_86976` | 2 | 1. Names a team called St. Louis Steamers, with no place of birth.<br>3. Defines the Midwest geographically but does not name Missouri as part of it. |
| `3hop1__601780_183029_831331` | 2 | 2. Describes a library's location east of Hamilton County, which does not establish a shared county border.<br>3. The site is described as lying in two counties, without explicitly establishing a common county border. |
| `3hop1__92903_53576_67134` | 2 | 2. The paragraph establishes Rome's broad historical importance and later decline, without pinning that role to the early fifth century.<br>3. 476 dates the deposition of the Western emperor. The date of the ecclesiastical split remains unverified. |
| `3hop1__755915_859552_846191` | 2 | 2. Jake's name appears with no family relation to Lawrence Kasdan.<br>3. American modifies the film, without establishing Jake Kasdan's citizenship. |
| `3hop1__299467_395094_64745` | 3 | 1. Lists both carriers as members of a group without a founding relation.<br>2. Locates SAS Group's headquarters but does not locate its separately named Scandinavian Airlines subsidiary.<br>3. Widespread use since the twentieth century does not supply a date of official designation. |
| `3hop1__60538_86983_516763` | 2 | 1. Alaska has the majority of North American wild grizzlies in this source. The question asks for all bears.<br>3. Lafayette Baker served the Union Army. Andrew Johnson is named as president rather than as a member of the branch. |
| `3hop1__424334_280480_194644` | 2 | 2. The city is in both counties. A shared boundary remains unverified.<br>3. A locality spanning counties does not directly give their boundary. This paragraph also names Lawrence County in Tennessee, distinct from the Missouri county in the related hop. |
| `3hop1__462228_183029_831331` | 2 | 2. Describes a library's location east of Hamilton County, which does not establish a shared county border.<br>3. The site is described as lying in two counties, without explicitly establishing a common county border. |
| `4hop1__632232_164954_6975_6862` | 3 | 1. The passage gives his role as a former dean, without any statement of education there.<br>2. Massachusetts is in MIT's name and the schools are listed separately. The passage never locates Harvard Business School.<br>4. $61,035 is explicitly the median family income, while the question asks for the average. |
| `4hop3__659370_691163_567839_65370` | 2 | 2. The raceway is in Henrico County and near Richmond's limits. Proximity alone does not state a common border.<br>3. Williamsburg is identified as the place she grew up rather than where she was born. |
| `4hop1__179385_534205_81195_43805` | 3 | 2. Locates Ceriani's appearances in Argentina, without a statement about Irigoyen's citizenship.<br>3. The paragraph traces humid air to the Pacific and describes cooling over the Andes. It describes warming after most moisture falls on the Chilean side, so it does not establish the specific warm, moist air mass in the question.<br>4. The Caroline Islands are described as an island group in central Micronesia, without identifying a country. |
| `4hop1__632232_164954_6975_6832` | 2 | 1. The passage gives his role as a former dean, without any statement of education there.<br>2. Massachusetts is in MIT's name and the schools are listed separately. The passage never locates Harvard Business School. |
| `4hop1__632232_164954_6975_6834` | 2 | 1. The passage gives his role as a former dean, without any statement of education there.<br>2. Massachusetts is in MIT's name and the schools are listed separately. The passage never locates Harvard Business School. |
| `4hop3__188052_32223_59173_831253` | 3 | 2. The text explicitly says official French approval was falsely claimed.<br>3. The text names Louis XVI's reign as the end of the palace's tenure as the principal royal residence. The identity of the last resident remains unverified.<br>4. Contrasts employment under Louis XVI and the Republic, without giving the direct succession relation. |
| `4hop1__783955_415728_50519_27157` | 2 | 1. Ismail Merchant is the film's director and is described as a producer in a partnership, but is not credited here as this film's producer.<br>2. Bombay is the film's setting, with no claim about the director's birthplace. |
| `4hop1__511550_166077_548045_159613` | 2 | 2. Stockholm modifies the rival club, and the headquarters of IF Brommapojkarna is not given.<br>4. The wish to rejoin Sweden is dated to 1917, while the decision kept the islands in Finland. |
| `4hop1__152871_84360_334118_85185` | 3 | 1. Las Vegas is a foundation project location, with no statement that Agassi is from there.<br>2. The source establishes historical ownership by Tony Hsieh and Downtown Project. Current ownership remains unverified.<br>4. The excerpt credits Basil Clarke in British public relations but says nothing about attending or leaving Harvard. |
| `4hop1__130510_85073_830682_68600` | 2 | 2. The excerpt names Las Vegas in a discussion of Southern Nevada without locating it in the southeast.<br>4. August 16, 1977 is Presley's death date, while the song was released earlier. |
| `4hop1__708978_84360_334118_85185` | 2 | 2. The source establishes historical ownership by Tony Hsieh and Downtown Project. Current ownership remains unverified.<br>4. The excerpt credits Basil Clarke in British public relations but says nothing about attending or leaving Harvard. |
| `4hop1__438258_730573_475503_32631` | 2 | 1. Describes the Imperial German Army's Alpenkorps, without mentioning Reichswehr or establishing succession.<br>3. Names the Kriegsmarine among the navies that built battleships but does not identify it in the requested operator role. |
| `4hop1__755460_31258_43153_32993` | 2 | 1. Tennessee is his district and workplace, but the birth statement supplies a date only.<br>3. The source says the ranges once attained similar elevations before erosion of the Appalachians. Their current relative heights remain unverified. |
| `4hop3__41457_84421_34135_35312` | 2 | 2. The hostage event and location are identifiable. The passage gives 52 people held for 444 days, conflicting with the question's count of 66.<br>3. The excerpt reports Xenophon’s impression of a resemblance. It supplies no comparison across languages to establish the closest match. |
| `4hop1__14045_93667_695397_12320` | 2 | 3. The terms refer to the same country, and the passage does not establish political succession.<br>4. The passage dates a relaxation of UK legislation to 1963. It does not establish the first time homebrewing was legally permitted. |
| `4hop1__286131_77886_77268_37154` | 2 | 2. House managers present the prosecution. The passage describes the Senate's trial role and does not identify the presiding officer.<br>4. The five-year term in this source belongs to Egypt's House. The preceding Speaker hop refers to the United States House. |
| `4hop3__146067_362455_28338_160498` | 2 | 1. Gives a death date and a city where Neagle worked, without giving his place of death.<br>4. The 9/11 passage names perpetrators and a target but gives no comparative largest claim or explicit al-Qaeda relation. |
| `4hop2__725032_5537_91861_124556` | 2 | 1. The event is held in Bangalore and draws teams from Asia. The wording does not explicitly locate the city on the continent.<br>3. The text states the first all-sea route from Europe to India, while the query adds a westward Pacific crossing. |

## Appendix C. Audit of the title-dependent sets

All 26 title-dependent hop instances have recorded sentence IDs and a matching title in the archived catalogue. `Complete` means every decomposed hop in the question has support with titles available.

| Question ID | Hop | Required title | Evidence IDs | Chain |
| --- | ---: | --- | --- | --- |
| `2hop__483813_20122` | 2 | Queen (band) | `p14_s3`, `p14_s4` | Complete |
| `2hop__360151_71652` | 2 | 2018 Malaysian general election | `p3_s0`, `p3_s1` | Complete |
| `2hop__452247_135703` | 2 | Nigeria | `p0_s0` | Complete |
| `2hop__370935_47314` | 2 | Country Strong | `p16_s0` | Complete |
| `3hop1__75023_58494_1861` | 3 | New York City | `p8_s6` | Incomplete |
| `3hop2__128609_51280_242202` | 2 | Mona Lisa Smile | `p10_s0` | Complete |
| `3hop1__157791_1887_50817` | 1 | Amalie Schoppe | `p19_s3` | Incomplete |
| `3hop1__50406_66733_33264` | 2 | Allied leaders of World War I | `p11_s0` | Complete |
| `3hop1__53592_66733_33264` | 1 | List of Asian countries by area | `p5_s0` | Complete |
| `3hop1__53592_66733_33264` | 2 | Allied leaders of World War I | `p11_s0` | Complete |
| `3hop1__5313_777020_31355` | 3 | Tennessee | `p11_s2` | Incomplete |
| `3hop2__307357_79453_66325` | 3 | Continental Army | `p15_s0` | Incomplete |
| `3hop1__4528_52205_55099` | 3 | Sons of Liberty (miniseries) | `p12_s0` | Complete |
| `3hop1__14045_93667_76403` | 2 | Robin Hood: Prince of Thieves | `p12_s0` | Complete |
| `3hop1__14045_93667_76403` | 3 | United Kingdom in the Eurovision Song Contest | `p7_s0`, `p7_s2`, `p7_s3` | Complete |
| `4hop3__3152_3356_32417_24628` | 3 | Charleston, South Carolina | `p4_s3` | Complete |
| `4hop2__724536_810753_75897_24472` | 3 | Portuguese Empire | `p10_s0`, `p10_s1`, `p10_s2` | Incomplete |
| `4hop3__630162_632690_682571_65370` | 3 | Willie Ramsdell | `p14_s0`, `p14_s1` | Incomplete |
| `4hop2__53235_90366_57802_311656` | 1 | List of European countries by area | `p19_s0` | Incomplete |
| `4hop3__312602_629330_158516_63115` | 1 | Tikhaya Sosna River | `p12_s1` | Incomplete |
| `4hop1__511550_166077_548045_159613` | 1 | Pontus Segerström | `p5_s0` | Incomplete |
| `4hop2__53235_33840_57802_311656` | 1 | List of European countries by area | `p4_s0` | Incomplete |
| `4hop3__73634_75897_26851_19700` | 2 | Portuguese Empire | `p10_s0`, `p10_s1`, `p10_s2` | Incomplete |
| `4hop1__14045_93667_695397_12320` | 2 | Robin Hood: Prince of Thieves | `p3_s0` | Incomplete |
| `4hop2__724536_444580_75897_19629` | 2 | Modicus | `p7_s0` | Incomplete |
| `4hop2__724536_444580_75897_19629` | 3 | Portuguese Empire | `p3_s0`, `p3_s1`, `p3_s2` | Incomplete |
