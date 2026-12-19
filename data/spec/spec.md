# Residential layout specification (demo) / مواصفات تخطيط الوحدات السكنية (نموذج)

Each clause has an id. The exact check for each id is in `plancheck/rules.py`. The numbers in
`SPEC` there are the only place the thresholds live.
لكل بند رقم تعريفي، والفحص الدقيق لكل بند موجود في `plancheck/rules.py`.

| Id | Clause (English) | البند (العربية) | How it is checked |
|---|---|---|---|
| R1 | Every habitable room (bedroom, living room, other room) shall receive daylight through at least one window or a glazed door to a balcony or terrace. | يجب أن تحصل كل غرفة سكنية (غرفة نوم، غرفة معيشة، غرفة أخرى) على إضاءة طبيعية من نافذة واحدة على الأقل أو من باب زجاجي يطل على شرفة أو تراس. | Windows assigned to rooms, plus doors whose other side is an outdoor space. |
| R2 | No bathroom or WC door shall open directly into the kitchen. | لا يجوز أن يُفتح باب الحمام أو دورة المياه مباشرةً على المطبخ. | Doors whose two sides are a wet room and a kitchen. |
| R3 | Every room shall be reachable from the entrance door. | يجب أن يكون الوصول إلى كل غرفة ممكناً من باب المدخل. | Graph search over doors and open-plan connections, starting outside. |
| R4 | Every habitable room shall have a floor area of at least 8.0 m². | يجب ألا تقل مساحة أرضية أي غرفة سكنية عن 8.0 م². | Polygon area. |
| R5 | The walking distance from the centre of every room to the entrance door shall not exceed 15 m. | يجب ألا تتجاوز مسافة السير من وسط أي غرفة إلى باب المدخل 15 متراً. | Exact shortest path inside each room polygon, chained through doors (Dijkstra). |

Notes:
- R1 was first written as "a window". On the 300-flat dev set that failed 69 flats, mostly rooms lit by
  a glazed balcony door, which building codes count as daylight. The clause was corrected to match how
  codes are written. The checker is only as good as the reading of the spec.
- R5's 15 m is a demo value. On the dev set, the median worst-room distance is 8.3 m and the 90th
  percentile is 12.0 m.
- Violations are rare in real flats (R1 5, R2 6, R3 0, R4 7, R5 7 of 300), so a checker that always says
  "pass" would look about 98% accurate. Evaluation therefore uses a stratified sample and reports how
  many real violations are caught.
