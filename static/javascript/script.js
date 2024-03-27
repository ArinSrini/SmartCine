var question = 1;
var query = '';

function startOver() {
    question = 1;
    query = '';
    $("#textInput").attr('readonly', false);
    $("#textInput").attr('placeholder', 'Type "skip" to skip this question');
    document.getElementById("userInput").scrollIntoView({ block: "start", behavior: "smooth" });
    $('#chatbox').children().last().removeClass();
    $('#chatbox').children().last().html('<p class="speech-bubble-user userText">start over</p>');
    var botHtml = "<div class='speech-bubble-bot botText'><div class='loading-bubble'></div><div class='loading-bubble'></div><div class='loading-bubble'></div></div>";
    $("#chatbox").append(botHtml);
    setTimeout(function () {
        $('#chatbox').children().last().html(getQuestionText());
    }, 500);
}

function getQuestionText() {
    if (question === 1) {
        return "What Movie Genre(s) are you interested in? (if multiple, please separate them with a comma)";
    } else if (question === 2) {
        return "Who are some actors within the genre that you love? (if multiple, please separate them with a comma)";
    } else if (question === 3) {
        return "Who are some directors within the genre that you love? (if multiple, please separate them with a comma)";
    } else if (question === 4) {
        return "What are some keywords that describe the movie you want to watch, like elements of the plot, whether or not it is about friendship, etc? (if multiple, please separate them with a comma)";
    }
}

function getBotResponse() {
    var rawText = $("#textInput").val();
    var userHtml = '<p class="speech-bubble-user userText">' + rawText + "</p>";
    $("#textInput").val("");
    $("#chatbox").append(userHtml);
    document.getElementById("userInput").scrollIntoView({ block: "start", behavior: "smooth" });

    if (rawText === 'skip') {
        // Skip current question
        question++;
        var botHtml = "<div class='speech-bubble-bot botText'><div class='loading-bubble'></div><div class='loading-bubble'></div><div class='loading-bubble'></div></div>";
        $("#chatbox").append(botHtml);
        setTimeout(function () {
            $('#chatbox').children().last().html(getQuestionText());
        }, 500);
        return;
    }

    if (question === 1 || question === 2 || question === 3 || question === 4) {
        question++;
        if (rawText !== 'skip') {
            query += ' ' + rawText.toLowerCase().split(' ').join('').split(',').join(' ');
        }
        var botHtml = "<div class='speech-bubble-bot botText'><div class='loading-bubble'></div><div class='loading-bubble'></div><div class='loading-bubble'></div></div>";
        $("#chatbox").append(botHtml);
        setTimeout(function () {
            $('#chatbox').children().last().html(getQuestionText());
        }, 500);
    }

    if (question === 5) {
        // Process query
        $.get("/get", { msg: query }).done(function (data) {
            // Display recommendations with posters and titles
            data.forEach(function (item) {
                var title = item[0];
                var imdb_id = item[1];
                var poster_path = item[2];
                var image_link = poster_path ? "https://image.tmdb.org/t/p/original/" + poster_path : "placeholder_image.jpg"; // Change to your placeholder image path
                var html = "<div><img src='" + image_link + "' style='width: 120px; margin: 0px; float: left; border: 1px solid black;' /><p>" + title + "</p></div>";
                $("#chatbox").append(html);
            });
            // Display start over message
            $("#chatbox").append("<div class='speech-bubble-start-over startOverText' onclick='startOver()'>start over</div>");
            document.getElementById("userInput").scrollIntoView({ block: "start", behavior: "smooth" });
            $("#textInput").attr('readonly', true);
            $("#textInput").attr('placeholder', 'Click on "start over"');
        });
    }
}

$("#textInput").keypress(function (e) {
    if (e.which == 13 && $("#textInput").val().length > 0) {
        getBotResponse();
    }
});

function handleSendBtn() {
    if ($("#textInput").val().length > 0) {
        getBotResponse();
    }
}
