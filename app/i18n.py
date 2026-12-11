"""Vietnamese / English interface.

The Vietnamese text itself is the translation key: templates call
``_('Trang chủ')`` and get "Trang chủ" in VI mode or "Home" in EN mode.
A tuple value is (singular, plural) and is chosen by the ``n`` argument.
The chosen language lives in the ``lang`` cookie, so it survives logout/login.
Movie data (titles, overviews, people) comes from TMDB and is already English.
"""

from datetime import datetime

from flask import current_app, has_request_context, request
from markupsafe import Markup

LANGS = ('vi', 'en')
DEFAULT_LANG = 'vi'
COOKIE = 'lang'
MONTHS_EN = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')

GENRES_VI = {
    'Action': 'Hành động',
    'Adventure': 'Phiêu lưu',
    'Animation': 'Hoạt hình',
    'Comedy': 'Hài',
    'Crime': 'Tội phạm',
    'Documentary': 'Tài liệu',
    'Drama': 'Chính kịch',
    'Family': 'Gia đình',
    'Fantasy': 'Giả tưởng',
    'Foreign': 'Quốc tế',
    'History': 'Lịch sử',
    'Horror': 'Kinh dị',
    'Music': 'Âm nhạc',
    'Mystery': 'Bí ẩn',
    'Romance': 'Lãng mạn',
    'Science Fiction': 'Khoa học viễn tưởng',
    'TV Movie': 'Phim truyền hình',
    'Thriller': 'Giật gân',
    'War': 'Chiến tranh',
    'Western': 'Viễn Tây',
}

EN = {
    # ---- Layout / navigation
    'Ngôn ngữ': 'Language',
    'Tiếng Việt': 'Vietnamese',
    'Tiếng Anh': 'English',
    'Thu gọn / mở menu': 'Collapse / expand menu',
    'Trang chủ DangNam Cinema': 'DangNam Cinema home',
    'Tìm kiếm phim': 'Search movies',
    'Tìm phim, đạo diễn, diễn viên…': 'Search movies, directors, actors…',
    'Tìm kiếm': 'Search',
    'Gu phim của bạn': 'Your taste',
    'Tài khoản': 'Account',
    'Tài khoản DangNam Cinema': 'DangNam Cinema account',
    'Hồ sơ gu phim': 'Taste profile',
    'Đổi thể loại yêu thích': 'Change favourite genres',
    'Đăng xuất': 'Log out',
    'Điều hướng chính': 'Main navigation',
    'Trang chủ': 'Home',
    'Khám phá': 'Explore',
    'Của bạn': 'You',
    'Lịch sử xem': 'Watch history',
    'Thư viện': 'Library',
    'Thể loại yêu thích': 'Favourite genres',
    'Thể loại': 'Genres',
    '✦ Gợi ý bằng AI': '✦ AI recommendations',
    'Mỗi lần tải lại trang chủ, bạn nhận 10 phim ngẫu nhiên trong 50 phim model chọn theo thói quen xem.': 'Every time you reload the home page you get 10 random movies out of the 50 the model picked from your viewing habits.',
    'Cuộn sang trái': 'Scroll left',
    'Cuộn sang phải': 'Scroll right',
    'Poster phim {title}': 'Poster of {title}',
    'Vì bạn đã xem': 'Because you watched',
    'Vì bạn thích phim {genre}': 'Because you like {genre} movies',
    # ---- Home
    'Lọc theo thể loại': 'Filter by genre',
    'Tất cả': 'All',
    '✦ Gu phim của bạn': '✦ Your taste',
    'Phim nổi bật': 'Featured movie',
    'AI chọn cho bạn hôm nay': 'AI pick for you today',
    'Đang thịnh hành': 'Trending now',
    'Xem ngay': 'Watch now',
    'Vì sao gợi ý?': 'Why this pick?',
    'Đề xuất cho bạn': 'Recommended for you',
    '10 phim ngẫu nhiên trong 50 phim model chọn từ thói quen xem của bạn. Tải lại trang để đổi lượt mới.': '10 random movies out of the 50 the model picked from your viewing habits. Reload the page for a new set.',
    'Dựa trên thể loại bạn chọn: {genres}. Xem thêm phim để gợi ý sát gu hơn.': 'Based on the genres you chose: {genres}. Watch more movies for closer recommendations.',
    'Những phim được xem nhiều nhất. Hãy xem vài phim để model hiểu gu của bạn.': 'The most watched movies. Watch a few so the model can learn your taste.',
    'Đổi lượt khác': 'Shuffle',
    'AI gợi ý': 'AI pick',
    'Chưa có phim để gợi ý': 'No movies to recommend',
    'Bạn đã xem hết danh mục rồi!': 'You have watched the whole catalogue!',
    'Tiếp tục xem': 'Continue watching',
    'Những phim bạn đang xem dở.': 'Movies you have not finished yet.',
    'Thịnh hành': 'Trending',
    'Được quan tâm nhiều nhất trên TMDB.': 'Most popular on TMDB.',
    'Xem tất cả': 'See all',
    'Hay nhất thể loại {genre}': 'Best of {genre}',
    'Thể loại bạn xem nhiều nhất, xếp theo điểm đánh giá.': 'The genre you watch most, sorted by rating.',
    # ---- Movie page
    'Bản xem thử demo': 'Demo preview',
    'Phim chưa có trailer, đang phát phim ngắn mở “{video}” (Blender Foundation, CC-BY).': 'No trailer available, playing the open short film “{video}” (Blender Foundation, CC-BY).',
    'Tìm trailer trên YouTube': 'Find the trailer on YouTube',
    '{v} lượt': ('{v} vote', '{v} votes'),
    'Đánh giá nhanh': 'Quick feedback',
    'Thích': 'Like',
    'Không thích': 'Dislike',
    'Chấm sao': 'Star rating',
    '{n} sao': ('{n} star', '{n} stars'),
    'Chấm điểm': 'Rate',
    'Đã lưu': 'Saved',
    'Xem sau': 'Watch later',
    'Chia sẻ': 'Share',
    'Đạo diễn': 'Director',
    'Diễn viên': 'Cast',
    'Khởi chiếu': 'Release date',
    'Ngôn ngữ gốc': 'Original language',
    'Bạn đã mở phim này <strong>{n}</strong> lần': (
        'You opened this movie <strong>{n}</strong> time',
        'You opened this movie <strong>{n}</strong> times',
    ),
    'Đã xem tổng <strong>{time}</strong>': 'Watched <strong>{time}</strong> in total',
    'Dữ liệu phim: TMDB 5000 Movie Dataset · Poster: Wikipedia (fair use)': 'Movie data: TMDB 5000 Movie Dataset · Posters: Wikipedia (fair use)',
    'Xem trên Wikipedia': 'View on Wikipedia',
    'Phim liên quan': 'Related movies',
    'Model so sánh embedding đã học của các phim để tìm phim giống phim này nhất.': 'The model compares learned movie embeddings to find the movies most similar to this one.',
    '✦ Model AI': '✦ AI model',
    'Cùng thể loại': 'Same genre',
    'Chưa tìm thấy phim liên quan.': 'No related movies found.',
    # ---- Explore / search
    'Phim {genre}': '{genre} movies',
    '{n} phim trong kho DangNam Cinema.': (
        '{n} movie in the DangNam Cinema catalogue.',
        '{n} movies in the DangNam Cinema catalogue.',
    ),
    '{n} phim thuộc thể loại {genre} trong kho DangNam Cinema.': (
        '{n} {genre} movie in the DangNam Cinema catalogue.',
        '{n} {genre} movies in the DangNam Cinema catalogue.',
    ),
    'Sắp xếp': 'Sort by',
    'Phổ biến nhất': 'Most popular',
    'Điểm cao nhất': 'Highest rated',
    'Mới nhất': 'Newest',
    'Cũ nhất': 'Oldest',
    'Chưa có phim': 'No movies yet',
    'Phân trang': 'Pagination',
    'Trang trước': 'Previous page',
    'Trang sau': 'Next page',
    'Tìm theo tên phim, đạo diễn hoặc diễn viên, kết hợp bộ lọc.': 'Search by title, director or actor, and combine filters.',
    'Từ khóa': 'Keywords',
    'Ví dụ: Nolan, Tom Hanks, Matrix…': 'e.g. Nolan, Tom Hanks, Matrix…',
    'Mọi thể loại': 'All genres',
    'Thập niên': 'Decade',
    'Mọi năm': 'All years',
    'Thập niên {d}': 'The {d}s',
    'Tìm': 'Search',
    '{n} kết quả': ('{n} result', '{n} results'),
    'cho “<strong>{q}</strong>”': 'for “<strong>{q}</strong>”',
    'Không tìm thấy phim phù hợp': 'No matching movies',
    'Thử từ khóa khác hoặc bỏ bớt bộ lọc nhé.': 'Try other keywords or remove some filters.',
    'Bạn muốn xem gì hôm nay?': 'What do you want to watch today?',
    'Nhập tên phim, đạo diễn, diễn viên hoặc chọn thể loại để bắt đầu.': 'Type a title, director or actor, or pick a genre to start.',
    # ---- History
    'Mọi phim bạn đã mở và thời gian xem thực tế. Đây là dữ liệu model dùng để hiểu gu của bạn.': 'Every movie you opened and how long you really watched it. This is the data the model uses to learn your taste.',
    'Xóa toàn bộ lịch sử xem? Gợi ý sẽ được tính lại từ đầu.': 'Clear your whole watch history? Recommendations will start over.',
    'Xóa toàn bộ lịch sử': 'Clear all history',
    'Hôm nay': 'Today',
    'Hôm qua': 'Yesterday',
    'Tuần này': 'This week',
    'Trước đó': 'Earlier',
    'Tiến độ xem': 'Watch progress',
    'Đã xem hết': 'Finished',
    'Đã xem {p}%': 'Watched {p}%',
    'Mới mở, chưa xem': 'Opened, not watched yet',
    'lượt dài nhất {time}': 'longest session {time}',
    'Xem lần cuối {when} ({ago})': 'Last watched {when} ({ago})',
    '{n} lần xem': ('{n} view', '{n} views'),
    'Tổng thời gian {time}': 'Total time {time}',
    'Bạn chấm {n}/5': 'You rated {n}/5',
    'Đã thích': 'Liked',
    'Trong danh sách xem sau': 'On your watch later list',
    'Xóa khỏi lịch sử': 'Remove from history',
    'Xóa': 'Remove',
    'Thống kê': 'Statistics',
    'phim đã xem': 'movies watched',
    'tổng thời gian xem': 'total watch time',
    'Lịch sử này được dùng để tạo 50 phim gợi ý. Phim đã xem sẽ không được gợi ý lại.': 'This history is used to build your 50 recommendations. Movies you have watched are not recommended again.',
    'Xem hồ sơ gu phim': 'View taste profile',
    'Bạn chưa xem phim nào': 'You have not watched anything yet',
    'Hãy ra trang chủ và chọn một bộ phim nhé.': 'Go to the home page and pick a movie.',
    'Về trang chủ': 'Back to home',
    # ---- Library
    'Thư viện của bạn': 'Your library',
    'Phim bạn đã thích và danh sách để dành xem sau.': 'Movies you liked and your watch later list.',
    'Phim đã thích': 'Liked movies',
    'Phim bạn thích được model ưu tiên khi tạo gợi ý.': 'The model favours movies you like when building recommendations.',
    'Chưa có phim nào': 'Nothing here yet',
    'Bấm “Thích” ở trang xem phim để lưu vào đây.': 'Press “Like” on a movie page to save it here.',
    'Danh sách trống': 'The list is empty',
    'Bấm “Xem sau” ở trang phim để để dành.': 'Press “Watch later” on a movie page to save it for later.',
    # ---- Taste profile
    'Cách model AI hiểu bạn: dữ liệu thói quen → 50 phim gợi ý → 10 phim ngẫu nhiên ở trang chủ.': 'How the AI model understands you: viewing habits → 50 recommendations → 10 random movies on the home page.',
    'Về trang chủ, lấy 10 phim mới': 'Back home for 10 new movies',
    'phim trong hồ sơ (đã xem / thích / chấm sao)': 'movies in your profile (watched / liked / rated)',
    'phim gợi ý dài hạn': 'long-term recommendations',
    'phim đã xem hoặc không thích, bị loại khỏi gợi ý': 'movies watched or disliked, excluded from recommendations',
    '{tensors} tensor · {matched}/{total} phim có embedding': '{tensors} tensors · {matched}/{total} movies with embeddings',
    'Không nạp được: {error}': 'Could not load: {error}',
    'Quy trình gợi ý': 'How recommendations work',
    'Model Neural Collaborative Filtering được train trên MovieLens 1M (6.040 người dùng, 3.706 phim). Website dùng embedding phim đã học để so độ giống nhau giữa các phim.': 'A Neural Collaborative Filtering model trained on MovieLens 1M (6,040 users, 3,706 movies). The website uses the learned movie embeddings to measure how similar movies are.',
    '① Thói quen: phim đã xem, số lần, thời gian xem, thích, chấm sao, thể loại đã chọn': '① Habits: movies watched, view count, watch time, likes, star ratings, chosen genres',
    '② Trộn embedding các phim đó thành “vector gu” của bạn': '② Blend those movies’ embeddings into your “taste vector”',
    '③ Chọn 50 phim gần nhất (cosine + thể loại), bỏ phim đã xem / không thích': '③ Pick the 50 closest movies (cosine + genres), skipping watched / disliked ones',
    '④ Mỗi lần tải trang chủ: ngẫu nhiên 10/50': '④ Every home page load: 10 random out of 50',
    'Thể loại bạn hay xem': 'Genres you watch',
    'Tỷ trọng theo trọng số các phim trong hồ sơ.': 'Share based on the weights of the movies in your profile.',
    'Tỷ trọng theo trọng số các phim trong hồ sơ và thể loại đã chọn ({genres}).': 'Share based on the weights of the movies in your profile and your chosen genres ({genres}).',
    '{genre}: trọng số {w} ({p}%)': '{genre}: weight {w} ({p}%)',
    'Chưa có dữ liệu.': 'No data yet.',
    'Phim tạo nên hồ sơ của bạn': 'Movies that shape your profile',
    'Trọng số = 1 + log(số lần xem) + log(phút xem) + thích (+1,5) + (sao − 3) × 0,75.': 'Weight = 1 + log(views) + log(minutes watched) + like (+1.5) + (stars − 3) × 0.75.',
    'Bạn chưa xem phim nào: gợi ý đang dựa trên thể loại đã chọn.': 'You have not watched anything yet: recommendations are based on your chosen genres.',
    '50 phim gợi ý dài hạn': '50 long-term recommendations',
    'Xếp theo điểm model. Các dòng tô xanh là 10 phim đang hiện ở trang chủ trong lần tải gần nhất.': 'Sorted by model score. Highlighted rows are the 10 movies shown on the home page at the last load.',
    'Phim': 'Movie',
    'Lý do': 'Reason',
    'Nguồn': 'Source',
    'Điểm': 'Score',
    'Vì bạn thích {genre}': 'Because you like {genre}',
    'Phổ biến': 'Popular',
    # ---- Auth / onboarding
    'Đăng nhập': 'Log in',
    'Phim hay, đúng gu bạn.': 'Great movies, matched to your taste.',
    'Model AI học từ những gì bạn xem để chọn 50 phim hợp gu, mỗi lần mở trang lại là một lượt gợi ý mới.': 'The AI model learns from what you watch to pick 50 movies for you, and every visit brings a fresh set.',
    'Chào mừng trở lại! Đăng nhập để xem gợi ý của bạn.': 'Welcome back! Log in to see your recommendations.',
    'Tên đăng nhập': 'Username',
    'Mật khẩu': 'Password',
    'Chưa có tài khoản?': 'No account yet?',
    'Tạo tài khoản': 'Create account',
    '✦ Tài khoản demo có sẵn lịch sử xem:': '✦ Demo account with a ready-made watch history:',
    'Bắt đầu hành trình xem phim.': 'Start your movie journey.',
    'Chọn thể loại yêu thích, xem vài phim và để model tìm phim hợp với bạn.': 'Pick your favourite genres, watch a few movies and let the model find the right ones for you.',
    'Chỉ mất vài giây.': 'It only takes a few seconds.',
    '3–30 ký tự: chữ, số và . _ -': '3–30 characters: letters, digits and . _ -',
    'Ít nhất 6 ký tự': 'At least 6 characters',
    'Đã có tài khoản?': 'Already have an account?',
    'Chọn thể loại yêu thích': 'Choose favourite genres',
    'MỘT CHÚT VỀ GU PHIM CỦA BẠN': 'A LITTLE ABOUT YOUR TASTE',
    'Hôm nay, bạn muốn xem gì?': 'What would you like to watch today?',
    'Chọn những thể loại bạn yêu thích. Model sẽ dùng chúng để gợi ý ngay từ lần đầu.': 'Choose the genres you love. The model uses them to recommend movies right away.',
    'Các thể loại đang được cập nhật. Bạn có thể bỏ qua để tiếp tục.': 'Genres are being updated. You can skip to continue.',
    'Đã chọn {n} thể loại': ('{n} genre selected', '{n} genres selected'),
    'Bỏ qua': 'Skip',
    'Khám phá phim của tôi →': 'Discover my movies →',
    'Gu phim có thể thay đổi. Bạn luôn có thể chọn lại trong menu tài khoản.': 'Tastes change. You can always choose again from the account menu.',
    # ---- Flash messages (routes.py)
    'Vui lòng đăng nhập để xem phim!': 'Please log in to watch movies!',
    'Đã xóa phim khỏi lịch sử xem.': 'Movie removed from your watch history.',
    'Đã xóa toàn bộ lịch sử xem.': 'Your watch history has been cleared.',
    'Tên đăng nhập 3–30 ký tự, chỉ gồm chữ, số và . _ -': 'Username must be 3–30 characters: letters, digits and . _ - only.',
    'Mật khẩu cần ít nhất 6 ký tự.': 'Password must be at least 6 characters.',
    'Tên đăng nhập đã tồn tại!': 'That username is already taken!',
    'Đăng ký thành công! Hãy đăng nhập.': 'Account created! Please log in.',
    'Sai tên đăng nhập hoặc mật khẩu!': 'Wrong username or password!',
    'Chọn ít nhất một thể loại hoặc nhấn Bỏ qua để tiếp tục.': 'Choose at least one genre or press Skip to continue.',
    # ---- JavaScript (main.js)
    'Đã thích phim. Model sẽ ưu tiên phim giống thế này.': 'Liked. The model will favour movies like this.',
    'Đã ghi nhận. Phim này sẽ không được gợi ý nữa.': 'Noted. This movie will not be recommended again.',
    'Đã bỏ đánh giá.': 'Feedback removed.',
    'Không lưu được, thử lại nhé.': 'Could not save, please try again.',
    'Bạn chấm {n} sao': ('You rated it {n} star', 'You rated it {n} stars'),
    'Đã xóa điểm': 'Rating removed',
    'Đã thêm vào Xem sau': 'Added to Watch later',
    'Đã bỏ khỏi Xem sau': 'Removed from Watch later',
    'Đã copy link phim': 'Movie link copied',
}

# Strings main.js needs, by the key it uses.
JS_STRINGS = {
    'liked': 'Đã thích phim. Model sẽ ưu tiên phim giống thế này.',
    'disliked': 'Đã ghi nhận. Phim này sẽ không được gợi ý nữa.',
    'reactionCleared': 'Đã bỏ đánh giá.',
    'saveFailed': 'Không lưu được, thử lại nhé.',
    'rateLabel': 'Chấm điểm',
    'rated': 'Bạn chấm {n} sao',
    'ratingCleared': 'Đã xóa điểm',
    'saved': 'Đã lưu',
    'watchLater': 'Xem sau',
    'addedLater': 'Đã thêm vào Xem sau',
    'removedLater': 'Đã bỏ khỏi Xem sau',
    'copied': 'Đã copy link phim',
    'genresSelected': 'Đã chọn {n} thể loại',
}


def current_lang():
    if has_request_context():
        lang = request.cookies.get(COOKIE)
        if lang in LANGS:
            return lang
    return DEFAULT_LANG


def _lookup(text, lang):
    if lang != 'en':
        return text
    translated = EN.get(text)
    if translated is None:
        if current_app and current_app.config.get('I18N_STRICT'):
            raise KeyError(f'Missing English translation: {text!r}')
        return text
    return translated


def gettext(text, **values):
    """Translate `text`; values are HTML-escaped into the {placeholders}."""
    translated = _lookup(text, current_lang())
    if isinstance(translated, tuple):
        translated = translated[0] if values.get('n') == 1 else translated[1]
    template = Markup(translated)
    return template.format(**values) if values else template


def js_strings():
    lang = current_lang()
    return {
        key: list(value) if isinstance(value, tuple) else str(value)
        for key, value in ((k, _lookup(v, lang)) for k, v in JS_STRINGS.items())
    }


# ---- Language-aware formatting ------------------------------------------
def genre_label(genre):
    return GENRES_VI.get(genre, genre) if current_lang() == 'vi' else genre


def number(value):
    text = f'{int(value or 0):,}'
    return text.replace(',', '.') if current_lang() == 'vi' else text


def runtime(minutes):
    if not minutes:
        return ''
    hours, rest = divmod(int(minutes), 60)
    if current_lang() == 'en':
        return f'{hours} hr {rest} min' if hours else f'{rest} min'
    return f'{hours} giờ {rest} phút' if hours else f'{rest} phút'


def duration(seconds):
    seconds = int(seconds or 0)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    en = current_lang() == 'en'
    h, m, s = ('hr', 'min', 'sec') if en else ('giờ', 'phút', 'giây')
    if hours:
        return f'{hours} {h} {minutes} {m}'
    if minutes:
        return f'{minutes} {m} {secs} {s}' if secs and minutes < 10 else f'{minutes} {m}'
    return f'{secs} {s}'


def date(value):
    if not value:
        return ''
    if current_lang() == 'en':
        return f'{MONTHS_EN[value.month - 1]} {value.day}, {value.year}'
    return value.strftime('%d/%m/%Y')


def timestamp(ts):
    if not ts:
        return ''
    moment = datetime.fromtimestamp(ts)
    return f'{moment:%H:%M} · {date(moment)}'


def ago(ts, now=None):
    if not ts:
        return ''
    now = now or datetime.now()
    delta = now - datetime.fromtimestamp(ts)
    seconds = int(delta.total_seconds())
    en = current_lang() == 'en'

    def unit(n, singular, plural, vi):
        return (f'{n} {singular if n == 1 else plural} ago') if en else f'{n} {vi} trước'

    if seconds < 60:
        return 'just now' if en else 'vừa xong'
    if seconds < 3600:
        return unit(seconds // 60, 'minute', 'minutes', 'phút')
    if seconds < 86400:
        return unit(seconds // 3600, 'hour', 'hours', 'giờ')
    if delta.days < 30:
        return unit(delta.days, 'day', 'days', 'ngày')
    return date(datetime.fromtimestamp(ts))
