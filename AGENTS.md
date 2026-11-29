# Permanent Agent & Project Rules (قواعد المشروع والوكيل الدائمة)

## 1. Git + GitHub Auto-Versioning Rule (قاعدة الفيرجنات التلقائية الدائمة)
بداية من v10 في videos1، و v17 في sprechen1، و v23 في german-coach، وبعد **أي تعديل** يتم إجراؤه في المشروع مستقبلاً (حتى لو كان تجريبياً أو قيد الاختبار):
1. **زيادة رقم الفيرجن تلقائياً**:
   - زيادة رقم الفيرجن في الكود، شارات الواجهة (UI Badges)، وعنوان الصفحة (Document Title).
2. **Git Commit واضح**:
   - تنفيذ `git add .` و `git commit -m "<type>(<version>): <summary>"` برسالة واضحة تحتوي على رقم الفيرجن وملخص التعديل.
3. **Git Tag**:
   - إنشاء Git Tag مطابق للفيرجن الجديد (مثل `git tag v17`).
4. **Push فوري مع الـ Tags على GitHub**:
   - رفع التعديلات فوراً إلى المستودع البعيد:
     `git push origin main && git push origin --tags`

## 2. Directory Synchronization (مزامنة المجلدات)
- ملفات `sprechen1` موجودة في مستودعين متزامنين: `/root/sprechen1/app` و `/root/videos1/sprechen1/app`.
- أي تعديل في أحدهما يجب نقله فوراً إلى الآخر لضمان التطابق التام.

## 3. Ports & Services (المنافذ والخدمات)
- **videos1**: المنصة الشاملة تعمل على المنفذ `8095` (خدمة `videos1.service`).
- **sprechen1** (Vocab Tutor): يعمل على المنفذ `8085` (خدمة `vocab-tutor.service`).
- **german-coach**: مدرب المحادثة يعمل على المنفذ `8000` (خدمة `german-coach.service`).
- بعد أي تعديل، يتم إعادة تشغيل الخدمات والتأكد من سلامتها.

## 4. Verification & Testing (الفحص والاختبار)
- تشغيل اختبارات pytest قبل عمل commit للتأكد من عدم كسر أي وظائف سابقة.
