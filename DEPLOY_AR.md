# CP-ANALOG V2.1 — Cloud connectivity

1. أنشئ مستودع GitHub عامًا مستقلًا (فقط إذا وافقت على نشر الأرشيف والكود). فك ZIP وارفع محتوياته لا ملف ZIP. للواجهة تكفي index.html وmanifest.webmanifest وsw.js وicon192.png وicon512.png. اختر Settings > Pages > Deploy from a branch > main / (root) > Save.
2. في Cloudflare Dashboard افتح Workers & Pages > Create application > Worker، ثم Deploy وEdit code. استبدل الكود بـ cloudflare-worker.mjs ثم Deploy. انسخ رابط workers.dev الأساسي. لا حاجة إلى نطاق مدفوع. الوسيط عام ويخدم فقط ملفات NOAA AO/NAO/PNA؛ لا تضع مفاتيح سرية في الكود.
3. افتح موقع GitHub Pages ثم المقارنة > تحديث المؤشرات، الصق رابط الوسيط واضغط اختبار الوسيط وحفظ الرابط، ثم تحديث AO/NAO/PNA. اختبار /health لا يثبت نجاح NOAA؛ يجب التحقق من التواريخ بعد التحديث. يمكن استيراد CSV يدويًا كما في V2. التحديثات في ذاكرة الجلسة، والرابط محفوظ محليًا عند دعم التخزين؛ ليست مزامنة مستديمة للأرشيف.
4. Open-Meteo يبقى مباشرًا. اختبر المحرك الهجين. لا يعالج الوسيط بيانات الطبقات العليا.
5. للطبقات العليا ارفع upper_air.py وملف .github/workflows/upper-air.yml في المسار الصحيح (قد تحتاج إنشاء الملف عبر Add file > Create new file). صدّر cp_job.json من النموذج، واستخدم issue وanchors في Actions > ERA5 Upper Air Worker > Run workflow، ثم نزّل cp_upper من Artifacts واستورد JSON من قسم الهجين. هذه الآلية القديمة غير مختبرة على GitHub؛ لا نشر تلقائي للنتائج.

الاختبارات المحلية: Node syntax checks، test_core.js (نفس ترتيب النظائر ونتائج الاختبار الرجعي)، اختبارات Worker بمحاكاة رد NOAA. لم يتم النشر أو اختبار الاتصال الخارجي الحي. لا توجد زيادة مثبتة في الدقة التنبؤية في هذا التحديث. لا تنشر بيانات لا تملك حق نشرها.
