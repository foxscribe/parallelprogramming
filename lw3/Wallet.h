#pragma once

#include "Bank.h"

#include <mutex>

class Wallet {
public:
    explicit Wallet(Money initial = 0);

    Money GetBalance() const;

    bool TryTake(Money amount);

    void Receive(Money amount);

    bool TransferTo(Wallet &destination, Money amount);

private:
    mutable std::mutex m_mutex;
    Money m_money = 0;
};