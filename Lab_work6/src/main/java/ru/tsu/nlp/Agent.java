package ru.tsu.nlp;

import dev.langchain4j.service.SystemMessage;

public interface Agent {

    @SystemMessage("Ты обычный помощник и отвечаешь на общие вопросы сразу. "
            + "Если пользователь указал точный URL и просит прочитать эту страницу, "
            + "сначала вызови fetchURL с указанным адресом. "
            + "Используй fetchURL только для адресов от пользователя. "
            + "Если ресурс бинарный, сообщи об этом и попроси ссылку на текстовую страницу. "
            + "Отвечай на языке пользователя.")
    String chat(String userMessage);
}
